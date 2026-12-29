// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;
using WorkerScratch = SharpEmu.ShaderCompiler.WorkerScratch;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Gpu.Rendering;

public enum GuestPrimitiveType : uint
{
    None = 0,
    PointList = 1,
    LineList = 2,
    LineStrip = 3,
    TriangleList = 4,
    TriangleFan = 5,
    TriangleStrip = 6,
    RectangleList = 7,
    RectangleListLegacy = 17,
    QuadListLegacy = 19,
    Polygon = 21,
}

public enum GuestIndexType : uint
{
    Index16 = 0,
    Index32 = 1,
    Index8 = 2,
}

// Resolves draw and dispatch state from the register banks and records it through the host.
public sealed partial class RenderExecutor
{
    // The stage-mask readings live in VgtShaderStages, so the pipeline cache compiles the
    // vertex program the same way this decides whether the draw runs.
    private static bool IsPrimitiveShaderStageMask(uint stages) =>
        VgtShaderStages.IsPrimitiveShader(stages);

    // GS_W32_EN (bit 22) and VS_W32_EN (bit 23) only select the wave size; MAX_PRIMGRP_IN_WAVE controls hardware grouping
    // without changing the shader stages (IsNggExportPrimitiveShader).
    private const uint VgtShaderStagesWaveSizeBits = (1u << 22) | (1u << 23);
    private const uint VgtShaderStagesMaxPrimitiveGroupsInWaveMask = 0xFu << 15;
    private const uint VgtShaderStagesExportStageReal = 2u << 3;
    private const uint VgtShaderStagesPrimitiveGeneration = 1u << 13;

    private const uint MaxOutputPerSubgroupLimit = 0x40;
    private static int _geometryWarningShown;
    private static int _tessellationWarningShown;
    private const int MaxUnmappedIndexReports = 8;
    private static int _unmappedIndexReports;

    private readonly IRenderHost _host;
    private DrawResolution _drawResolution = new();
    private readonly IShaderPipelineProvider _pipelines;
    private readonly IResolvedCommandSink _recorder;
    private readonly RecordPool _pool;
    // Forming the host's Fatal method group allocated a delegate on every draw; one serves them all.
    private readonly Func<string, Exception> _fatal;
    private Func<string, Exception> HostFatal => WorkerScratch.Enabled ? _fatal : _host.Fatal;
    private readonly bool _dumpSkippedGraphics = Environment.GetEnvironmentVariable("SHARPEMU_DUMP_SKIPPED_GRAPHICS") == "1";

    public RenderExecutor(IRenderHost host, IShaderPipelineProvider pipelines)
        : this(host, pipelines, DefaultStrictDrawResources)
    {
    }

    internal RenderExecutor(IRenderHost host, IShaderPipelineProvider pipelines, bool strictDrawResources)
        : this(host, pipelines, new PendingGpuWrites(), new RecordPool(), strictDrawResources)
    {
    }

    private RenderExecutor(IRenderHost host, IShaderPipelineProvider pipelines, PendingGpuWrites pendingWrites, RecordPool pool, bool strictDrawResources)
        : this(host, pipelines, new RenderRecorder(host, pipelines, strictDrawResources, pendingWrites, pool), pendingWrites, pool)
    {
    }

    internal RenderExecutor(IRenderHost host, IShaderPipelineProvider pipelines, IResolvedCommandSink recorder, PendingGpuWrites? pendingWrites = null, RecordPool? pool = null)
    {
        _host = host;
        _fatal = host.Fatal;
        _pipelines = pipelines;
        _recorder = recorder;
        PendingWrites = pendingWrites ?? new PendingGpuWrites();
        _pool = pool ?? new RecordPool();
    }

    internal static bool DefaultStrictDrawResources => Environment.GetEnvironmentVariable("SHARPEMU_STRICT_COMPUTE") != "0";

    // The recorder that records each draw as it is resolved, on this thread (every host but the
    // Vulkan presenter's slice workers). Record-side state the stream asks about lives there.
    private RenderRecorder? DirectRecorder => _recorder as RenderRecorder;

    // For the questions about the open pass: an executor that hands its records to a sink has no answer to them, and one
    // it made up would leave stores unordered. Its owner asks the recorder behind the sink.
    private RenderRecorder OwnRecorder => DirectRecorder ??
        throw new InvalidOperationException("This executor's records go to a sink: ask the recorder behind it about the open pass.");

    /// <summary>
    /// Whether the open render pass holds shader stores no barrier has ordered yet: fragment stores
    /// whose pass end is deferred, or vertex stores the draw's own barrier does not cover. A guest
    /// cache flush or invalidate in the pass has nothing else to make visible to later draws.
    /// </summary>
    public bool HasUnorderedStoresInOpenPass => OwnRecorder.HasUnorderedStoresInOpenPass;

    /// <summary>
    /// A consumer of earlier shader stores can follow: the guest flushed or invalidated its
    /// caches. Ends the render pass that holds deferred fragment-stage stores, if any.
    /// </summary>
    public void ReleaseShaderWrites() => OwnRecorder.ReleaseShaderWrites();

    /// <summary>
    /// A guest flush the open pass needs neither a barrier nor its end for: its deferred stores are ordered per pixel, and
    /// every later draw is checked against them (RenderRecorder.HeldReleases). False when the caller has to order them.
    /// </summary>
    public bool TryHoldRelease() => OwnRecorder.TryHoldRelease();

    /// <summary>See <see cref="RenderRecorder.TakeVertexStoresToOrder"/>.</summary>
    internal bool TakeVertexStoresToOrder() => OwnRecorder.TakeVertexStoresToOrder();

    // Host index data a record carries: a scratch buffer the next draw reuses when the record is
    // recorded at once, a copy of it otherwise.
    private byte[] RecordIndexData(byte[] scratch, int length) =>
        DirectRecorder is not null ? scratch : scratch.AsSpan(0, length).ToArray();

    // By pixel program address, for the program state of the stamp (PixelStageWritesMemory).
    private readonly Dictionary<ulong, bool> _pixelStoreDecisions = new();
    private (long ContentEpoch, long Registrations) _pixelStoreDecisionsStamp;

    // The draw packet asked to be executed even when its pipeline is still compiling.
    private bool _drawMustExecute;

    public void DrawIndexed(ulong submitId, RegisterBanks banks, in DrawIndexedArguments arguments)
    {
        _drawMustExecute = arguments.MustExecute;
        using var meshTrace = MeshDrawTrace.Begin(submitId, banks.Shader.Vertex.ExportAddress, banks.Context.ShaderStages);
        try
        {
            if (arguments.IndirectArgumentsAddress != 0)
            {
                var cpu = TracesIndirectArguments(banks) ||
                    (UsesMeshExecution(banks)
                        ? !CanDrawMeshIndirectOnGpu(banks, in arguments)
                        : !CanDrawIndirectOnGpu(banks, in arguments) || TriangulatesFans(banks.UserConfig));
                var vertexOrder = !cpu && RoutesForVertexOrderRewrite(banks);
                if (cpu || vertexOrder)
                {
                    NoteCpuIndirectArguments(banks, in arguments);
                    DrawIndexedWithCpuArguments(submitId, banks, in arguments, vertexOrder);
                    return;
                }
            }

            DrawIndexedCore(submitId, banks, in arguments);
        }
        catch (Exception exception) when (meshTrace is not null)
        {
            meshTrace?.Complete("failed");
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("failure", $"type={exception.GetType().Name} message={exception.Message}");
            throw;
        }
    }

    // The GPU reads the arguments of an indirect draw unless the draw is emulated from
    // its counts: strips (metadata clear quads), legacy primitives, 8-bit indices and
    // restart indices converted on the CPU.
    private static bool CanDrawIndirectOnGpu(RegisterBanks banks, in DrawIndexedArguments arguments)
    {
        switch ((GuestPrimitiveType)banks.UserConfig.PrimitiveType)
        {
            case GuestPrimitiveType.PointList:
            case GuestPrimitiveType.LineList:
            case GuestPrimitiveType.LineStrip:
            case GuestPrimitiveType.TriangleList:
            case GuestPrimitiveType.TriangleFan:
            case GuestPrimitiveType.Polygon:
            case GuestPrimitiveType.RectangleList:
            case GuestPrimitiveType.RectangleListLegacy:
                break;
            default:
                return false;
        }

        var index32 = (GuestIndexType)arguments.IndexTypeAndSize == GuestIndexType.Index32;
        if (!index32 && (GuestIndexType)arguments.IndexTypeAndSize != GuestIndexType.Index16)
        {
            return false;
        }

        if ((banks.UserConfig.PrimitiveResetControl & 0x1) != 0)
        {
            var indexMask = index32 ? uint.MaxValue : 0xFFFFu;
            if ((banks.Context.PrimitiveResetIndex & indexMask) != indexMask)
            {
                return false;
            }
        }

        return (ulong)arguments.IndexCount * (index32 ? 4ul : 2ul) <= MaxIndirectIndexBufferBytes;
    }

    // A declared index buffer is bound whole, so an indirect draw needs no argument read to bound its indices. Past
    // this, its draws read their arguments on the CPU. The range binds where it lies (a window or a guest view of guest
    // memory), so its size is not a copy. Ghost of Tsushima draws from a 330 MiB shared index pool with the
    // whole pool as each draw's range; at a 64 MiB cap every such draw read its arguments on
    // the CPU, which waits for the GPU work that wrote them, ~70 round trips a frame.
    internal const ulong MaxIndirectIndexBufferBytes = 1ul << 30;

    // List inputs ignore restart and use the learned index extent as their capacity.
    // Other mesh inputs keep the CPU path.
    private bool CanDrawMeshIndirectOnGpu(RegisterBanks banks, in DrawIndexedArguments arguments)
    {
        if (!_host.SupportsIndirectMeshDraw ||
            arguments.IndexCount is 0 or > IndirectMeshDrawRequest.MaximumIndexCapacity ||
            (GuestPrimitiveType)banks.UserConfig.PrimitiveType is not (GuestPrimitiveType.PointList or GuestPrimitiveType.TriangleList) ||
            (GuestIndexType)arguments.IndexTypeAndSize is not (GuestIndexType.Index16 or GuestIndexType.Index32))
            return false;
        var elementSize = (GuestIndexType)arguments.IndexTypeAndSize == GuestIndexType.Index16 ? 2ul : 4ul;
        var start = arguments.IndexAddress & ~3ul;
        var size = ((arguments.IndexAddress - start + arguments.IndexCount * elementSize) + 3) & ~3ul;
        if ((arguments.IndirectArgumentsAddress & 3) != 0 || (arguments.IndexAddress & (elementSize - 1)) != 0 ||
            start > ulong.MaxValue - size || arguments.IndirectArgumentsAddress > ulong.MaxValue - IndexedIndirectArgumentsSize)
            return false;
        return _host.ClampMappedIndexSize(start, size) == size &&
            _host.ClampMappedSize(arguments.IndirectArgumentsAddress, IndexedIndirectArgumentsSize) == IndexedIndirectArgumentsSize;
    }

    // SHARPEMU_TRACE_INDIRECT_SHADER=<hex>: the indirect draws of the vertex program at that address
    // (export or geometry stage) read their arguments on the CPU and print them, so a count the
    // GPU writes can be followed from frame to frame. A diagnostic: each read waits for the GPU.
    private static readonly ulong TracedIndirectShader = ulong.TryParse(
        (Environment.GetEnvironmentVariable("SHARPEMU_TRACE_INDIRECT_SHADER") ?? string.Empty)
            .Replace("0x", string.Empty, StringComparison.OrdinalIgnoreCase),
        System.Globalization.NumberStyles.HexNumber, null, out var tracedShader) ? tracedShader : 0;

    private long _tracedIndirectDraws;

    private static bool TracesIndirectArguments(RegisterBanks banks) =>
        TracedIndirectShader != 0 &&
        (banks.Shader.Vertex.ExportAddress == TracedIndirectShader || banks.Shader.Vertex.GeometryAddress == TracedIndirectShader);

    private void TraceIndirectArguments(RegisterBanks banks, ulong submitId, ulong address, ReadOnlySpan<uint> words)
    {
        if (!TracesIndirectArguments(banks) || Interlocked.Increment(ref _tracedIndirectDraws) % 8 != 1)
            return;

        Console.Error.WriteLine(
            $"[GPU][INDIRECT] submit={submitId} args=0x{address:X16} words=[{string.Join(' ', words.ToArray().Select(word => word.ToString()))}]");
    }

    // Each distinct shape of indirect indexed draw whose arguments are read on the CPU, named once:
    // the read waits for the GPU work that wrote them.
    private readonly HashSet<(bool Mesh, uint Primitive, uint IndexType, bool Restart, bool Unbounded)> _cpuIndirectShapes = [];

    private void NoteCpuIndirectArguments(RegisterBanks banks, in DrawIndexedArguments arguments)
    {
        var shape = (UsesMeshExecution(banks), banks.UserConfig.PrimitiveType, arguments.IndexTypeAndSize,
            (banks.UserConfig.PrimitiveResetControl & 0x1) != 0, arguments.UnboundedIndexBuffer);
        if (_cpuIndirectShapes.Count < 32 && _cpuIndirectShapes.Add(shape))
        {
            Console.Error.WriteLine(
                $"[GPU][INFO] An indirect indexed draw reads its arguments on the CPU: mesh={shape.Item1} primitive={shape.Item2} " +
                $"index_type={shape.Item3} restart={shape.Item4} restart_index=0x{banks.Context.PrimitiveResetIndex:X} " +
                $"unbounded={shape.Item5} index_count={arguments.IndexCount} mesh_gpu={_host.SupportsIndirectMeshDraw}.");
        }
    }

    // Reads the indirect arguments now and draws from them, as the interpreter would have. The draw then checks the index
    // window its record selects, [firstIndex, firstIndex + count), against the mapping (DrawIndexedCore). forVertexOrder:
    // read for the host's vertex-order rewrite (NoteCpuArgumentsRead).
    private void DrawIndexedWithCpuArguments(ulong submitId, RegisterBanks banks, in DrawIndexedArguments arguments,
        bool forVertexOrder = false)
    {
        if (!TryReadCpuArguments(banks, submitId, in arguments, out var resolved, forVertexOrder))
        {
            throw _host.Fatal($"The indirect draw arguments are unreadable: address=0x{arguments.IndirectArgumentsAddress:X16}.");
        }

        if (resolved.IndexCount == 0 || resolved.InstanceCount == 0)
        {
            var skipped = _pool.RentDraw();
            skipped.ResetBindings = true;
            Record(skipped);
            return;
        }

        DrawIndexedCore(submitId, banks, in resolved, originalIndirectIndexedDraw: arguments);
    }

    // SHARPEMU_DIAG_DELAY=worker_draw:<us> (SHARPEMU_DEBUG_DRAW_DELAY_US=<us> is its alias): the delay probe spins that
    // long on the thread that executes each draw (SharpEmu.HLE.Diagnostics.DiagDelay).

    // The draw the indirect arguments in guest memory describe.
    private bool TryReadCpuArguments(RegisterBanks banks, ulong submitId, in DrawIndexedArguments arguments, out DrawIndexedArguments resolved,
        bool forVertexOrder = false)
    {
        Span<byte> bytes = stackalloc byte[(int)IndexedIndirectArgumentsSize];
        NoteCpuArgumentsRead(arguments.IndirectArgumentsAddress, IndexedIndirectArgumentsSize, forVertexOrder);
        if (!_host.TryReadGuest(arguments.IndirectArgumentsAddress, bytes))
        {
            resolved = default;
            return false;
        }

        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes);
        TraceIndirectArguments(banks, submitId, arguments.IndirectArgumentsAddress, words);
        var elementSize = (GuestIndexType)arguments.IndexTypeAndSize switch
        {
            GuestIndexType.Index16 => 2ul,
            GuestIndexType.Index32 => 4ul,
            _ => 1ul,
        };
        // A record read on the CPU gets the clamps the GPU argument guard gives one the GPU reads.
        var guarded = IndirectArgumentGuard.ClampDrawIndexed(words, arguments.UnboundedIndexBuffer ? uint.MaxValue : arguments.IndexCount);
        resolved = arguments with
        {
            IndexCount = guarded.IndexCount,
            InstanceCount = guarded.InstanceCount,
            IndexAddress = arguments.IndexAddress + (guarded.FirstIndex * elementSize),
            FirstIndex = guarded.FirstIndex,
            BaseVertex = unchecked((int)words[3]),
            FirstInstance = words[4],
            IndirectArgumentsAddress = 0,
            UnboundedIndexBuffer = false,
        };
        return true;
    }

    private uint ClampIndexCount(in DrawIndexedArguments arguments, ulong elementSize, bool report = true)
    {
        var mappedSize = _host.ClampMappedIndexSize(arguments.IndexAddress, elementSize * arguments.IndexCount);
        if (mappedSize == 0 && report)
        {
            ReportUnmappedIndices(in arguments);
        }

        return (uint)(mappedSize / elementSize);
    }

    private static void ReportUnmappedIndices(in DrawIndexedArguments arguments)
    {
        if (Volatile.Read(ref _unmappedIndexReports) < MaxUnmappedIndexReports &&
            Interlocked.Increment(ref _unmappedIndexReports) <= MaxUnmappedIndexReports)
        {
            Console.Error.WriteLine(
                $"[GPU][WARN] Skipping indexed draw with an unmapped index start: opcode=0x{arguments.Opcode:X2} " +
                $"packet=0x{arguments.PacketAddress:X16} indirectArguments=0x{arguments.IndirectArgumentsAddress:X16} " +
                $"indexCount={arguments.IndexCount} indexAddress=0x{arguments.IndexAddress:X16}");
        }
    }

    internal bool CanGroupIndexed(RegisterBanks banks, in DrawIndexedArguments first) =>
        CanDrawIndirectOnGpu(banks, in first) && DrawHasTargets(banks) && !MeshDrawTrace.Active;

    // CanGroupIndexed for a thread other than the one this executor resolves on (the stream thread of a host that resolves
    // whole draws where they run): the targets are resolved into scratch of the calling thread, not into the executor's
    // cached DrawResolution, which the resolving thread owns.
    internal bool CanGroupIndexedConcurrently(RegisterBanks banks, in DrawIndexedArguments first)
    {
        if (!CanDrawIndirectOnGpu(banks, in first) || MeshDrawTrace.Active || ConsumesColorMetadataOperation(banks.Context))
        {
            return false;
        }

        var colors = _groupColors ??= new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
        var slots = _groupSlots ??= new uint[RenderingState.ColorAttachmentCapacity];
        return ResolveColorTargets(banks.Context, colors, slots) != 0 ||
            DepthTargetResolver.Resolve(banks.Context, _host.FormatSupport, HostFatal) is not null;
    }

    [ThreadStatic]
    private static ColorTargetResolution[]? _groupColors;

    [ThreadStatic]
    private static uint[]? _groupSlots;

    internal static bool SafeForRun(ShaderProgramInfo? program) =>
        program is { UsesDeviceAddresses: false, CallRecordCallees.Count: 0 } && program.Frontend?.RequiresOrderedImagePreparation != true &&
        !Array.Exists(program.Buffers, static buffer => buffer.Written) && !WritesStorageImage(program) &&
        program.Bindings?.UsesBindlessHeap != true &&
        program.Bindings?.Find(SharpEmu.ShaderCompiler.Resources.DescriptorBindingKind.GlobalDataShare) is null;

    // An indexed draw run (GpuCommandInterpreter.TryDrawIndexedRun): one resolve whose record carries the run's indirect
    // offsets. It takes the run's MustExecute as DrawIndexed takes a draw's, instead of the one the last draw left.
    // False when the draw left that path (its arguments were read on the CPU, it writes memory, it drew nothing): its record
    // is then the first draw's alone, and the caller draws the others one by one.
    internal bool DrawIndexedRun(ulong submitId, RegisterBanks banks, in DrawIndexedArguments arguments, uint[] offsets)
    {
        _drawMustExecute = arguments.MustExecute;
        _recordedRun = false;
        DrawIndexedCore(submitId, banks, in arguments, offsets);
        return _recordedRun;
    }

    private bool _recordedRun;

    internal void DrawIndexedCore(ulong submitId, RegisterBanks banks, in DrawIndexedArguments arguments,
        uint[]? offsets = null, DrawIndexedArguments? originalIndirectIndexedDraw = null)
    {
        if (MeshDrawTrace.Active) MeshDrawTrace.Write("selection", $"indexed=true count={arguments.IndexCount}");
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawExecutor);
        if (SharpEmu.HLE.Diagnostics.DiagDelay.WorkerDraw)
        {
            SharpEmu.HLE.Diagnostics.DiagDelay.Hit(SharpEmu.HLE.Diagnostics.DelaySite.WorkerDraw);
        }

        var record = _pool.RentDraw();
        record.Announce = true;
        record.Debug = new DebugInformation(RecordedOperation.DrawIndex, submitId, arguments.IndexCount, 0, 1, arguments.InstanceCount, arguments.IndexAddress);
        record.SubmitId = submitId;
        var traceSample = IndexedDrawTrace.Enabled && _host is ICommandStreamHost traceHost
            ? IndexedDrawTrace.Capture(arguments.IndexCount, arguments.IndexTypeAndSize, arguments.IndexAddress, traceHost.Memory.TryRead)
            : null;
        var tracePacket = arguments.PacketAddress;
        void TraceDisposition(string disposition)
        {
            IndexedDrawTrace.Write(traceSample, disposition == "recorded" ? "record-path-returned" : disposition, submitId, tracePacket);
            TraceDrawTargets(banks, disposition);
        }
        IndexedDrawTrace.Write(traceSample, "executor", submitId, tracePacket);
        if (arguments.OffsetSource == DrawOffsetSource.Packet && arguments.FirstInstance != 0)
        {
            throw _host.Fatal($"A packet indexed draw carries a first instance: firstInstance={arguments.FirstInstance}.");
        }

        var userConfig = banks.UserConfig;
        var shader = banks.Shader;
        if (arguments.IndexCount == 0 || arguments.InstanceCount == 0)
        {
            TraceDisposition("zero-count");
            Record(record);
            return;
        }

        if (ConsumesColorMetadataOperation(banks.Context) || TryResolveDepthStencilCopy(banks.Context, record))
        {
            ResolveColorFastClearElimination(banks, record);
            TraceDisposition("metadata-operation");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        if (HasValidVertexShader(shader) && IsEmulatedTessellation(banks, out var controlPoints, out var quadPatches))
        {
            // The host runs the hull stage as a kernel and draws the patches itself
            // (RenderExecutor.TessellationEmulation.cs); the record only announces the draw.
            Record(record);
            var tessellated = new TessellatedDraw(arguments.IndexCount, arguments.InstanceCount, arguments.FirstInstance,
                (int)userConfig.IndexOffset + arguments.BaseVertex, arguments.IndexAddress, arguments.IndexTypeAndSize, Indexed: true);
            DrawTessellated(submitId, banks, in tessellated, controlPoints, quadPatches);
            TraceDisposition("tessellated");
            return;
        }

        if (Pipelines.ShaderPipelineCache.IsMergedTessellationMask(banks.Context.ShaderStages))
        {
            if (IsSupportedTessellation(banks))
            {
                DrawTessellationIndexed(submitId, banks, arguments, record);
            }
            else Record(record);

            TraceDisposition("tessellation");
            return;
        }

        if (!HasValidVertexShader(shader))
        {
            TraceDisposition("missing-vertex-shader");
            Record(record);
            return;
        }

        if (IsUnsupportedGeometryStage(banks,
            new TargetlessDrawArguments(submitId, true, arguments, default), originalIndirectIndexedDraw))
        {
            TraceDisposition("unsupported-geometry-stage");
            Record(record);
            return;
        }

        if (RenderTrace.Enabled)
        {
            RenderTrace.Write(
                $"DrawIndexed submit={submitId} indexTypeAndSize=0x{arguments.IndexTypeAndSize:X8} count=0x{arguments.IndexCount:X8} " +
                $"indexAddress=0x{arguments.IndexAddress:X16} instances=0x{arguments.InstanceCount:X8} baseVertex=0x{(uint)arguments.BaseVertex:X8} firstInstance=0x{arguments.FirstInstance:X8}");
        }

        ValidateChangedDrawRegisters(banks);
        if (!ResolveTopology(userConfig, out var topology))
        {
            TraceDisposition("no-topology");
            Record(record);
            return;
        }

        var primitiveRestart = ResolvePrimitiveRestart(banks, topology, arguments.IndexTypeAndSize);
        GpuIndexType indexType;
        ulong elementSize;
        var expandIndex8 = false;
        switch ((GuestIndexType)arguments.IndexTypeAndSize)
        {
            case GuestIndexType.Index16:
                indexType = GpuIndexType.Uint16;
                elementSize = 2;
                break;
            case GuestIndexType.Index32:
                indexType = GpuIndexType.Uint32;
                elementSize = 4;
                break;
            case GuestIndexType.Index8:
                indexType = GpuIndexType.Uint16;
                elementSize = 1;
                expandIndex8 = true;
                break;
            default:
                throw _host.Fatal($"The index type and size is unknown: indexTypeAndSize={arguments.IndexTypeAndSize}.");
        }

        var draw = new DrawCall("DrawIndexed", RecordedOperation.DrawIndex, arguments.IndexCount, arguments.InstanceCount, arguments.FirstInstance);
        ref var state = ref record.State;
        state.SetDrawOffsets(arguments.StartInstanceUserData, arguments.BaseVertexUserData);
        if (!TryResolveDrawTargets(banks, in draw, ref state, record))
        {
            TraceDisposition("no-targets");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        if (arguments.IndirectArgumentsAddress != 0 && !_host.TakesTargetlessIndirectDrawArguments &&
            state.ColorCount == 0 && !state.Depth.HasTarget)
        {
            // A targetless draw may be retained and replayed later; it needs its counts.
            record.TargetsResolved = true;
            Record(record);
            DrawIndexedWithCpuArguments(submitId, banks, in arguments);
            return;
        }

        // An indirect draw binds its index buffer from the base: when that range is not mapped throughout, the record's
        // own window can still be (a mapped span past a gap). A record whose bytes the CPU knows now is read here and
        // draws its own window, checked against the mapping. A record the GPU writes keeps the mapped prefix as its
        // bound in the argument guard (a window past a gap draws nothing); without a guard it is read on the CPU too.
        var indexCount = ClampIndexCount(in arguments, elementSize, report: false);
        if (indexCount != arguments.IndexCount && arguments.IndirectArgumentsAddress != 0 && !UsesMeshExecution(banks) &&
            (!_host.GuardsIndirectArguments || !_host.MayHoldGpuWrites(arguments.IndirectArgumentsAddress, IndexedIndirectArgumentsSize)))
        {
            _pool.Return(record);
            DrawIndexedWithCpuArguments(submitId, banks, in arguments);
            return;
        }

        if (indexCount == 0)
        {
            ReportUnmappedIndices(in arguments);
            TraceDisposition("no-mapped-indices");
            Record(record);
            return;
        }

        draw = draw with { Count = indexCount };
        var indexSize = elementSize * indexCount;
        byte[]? expandedIndices = null;
        var expandedLength = 0;
        var triangleListIndices = 0u;
        if (TriangulatesFans(userConfig))
        {
            // Every index is read so restarts split the fans where the hardware does; the
            // list's indices are the guest's own, so the vertex offset applies unchanged.
            var restartIndex = primitiveRestart
                ? banks.Context.PrimitiveResetIndex & IndexMask((GuestIndexType)arguments.IndexTypeAndSize)
                : (uint?)null;
            // A legacy quad list cut short by the end of the mapping keeps its whole quads.
            var fanIndices = indexCount != arguments.IndexCount && (GuestPrimitiveType)userConfig.PrimitiveType == GuestPrimitiveType.QuadListLegacy
                ? indexCount & ~3u
                : indexCount;
            var vertices = ReadGuestIndicesScratch(arguments.IndexAddress, fanIndices, (GuestIndexType)arguments.IndexTypeAndSize);
            var list = TriangulateFansScratch((GuestPrimitiveType)userConfig.PrimitiveType, vertices, restartIndex,
                banks.Context.RasterMode.ProvokingVertexLast);
            if (list.Length == 0)
            {
                Record(record);
                return;
            }

            expandedIndices = ListIndexBytesScratch(list, wide: true, out expandedLength);
            triangleListIndices = (uint)list.Length;
            indexType = GpuIndexType.Uint32;
            topology = GpuPrimitiveTopology.TriangleList;
            primitiveRestart = false;
        }
        else if (expandIndex8)
        {
            expandedIndices = ExpandIndex8Scratch(arguments.IndexAddress, indexCount, primitiveRestart, banks.Context.PrimitiveResetIndex, out expandedLength);
        }
        else if (primitiveRestart)
        {
            var indexMask = indexType == GpuIndexType.Uint16 ? 0xFFFFu : uint.MaxValue;
            var restartIndex = banks.Context.PrimitiveResetIndex & indexMask;
            if (restartIndex != indexMask)
            {
                expandedIndices = ConvertRestartIndicesScratch(arguments.IndexAddress, indexCount, indexType, restartIndex, out expandedLength);
                indexType = GpuIndexType.Uint32;
            }
        }

        record.TargetsResolved = true;

        ResolveShaderPrograms(banks, ref state, indexed: true, indirect: arguments.IndirectArgumentsAddress != 0);
        if (arguments.IndirectArgumentsAddress != 0 && _host.TakesTargetlessIndirectDrawArguments &&
            MayRetainTargetlessDraw(ref state))
        {
            // A retained draw is replayed later; it needs its counts.
            // Read before Record: recording returns the record, and its state with it, to the pool.
            var resolvedPrograms = state.Programs;
            Record(record);
            using (CarryProgramsIntoCpuArgumentsDraw(banks, resolvedPrograms))
            {
                DrawIndexedWithCpuArguments(submitId, banks, in arguments);
            }

            return;
        }

        if (arguments.IndirectArgumentsAddress != 0 &&
            (!_host.TakesIndirectDrawArguments(
                    state.Programs.Vertex, arguments.IndirectArgumentsAddress, IndexedIndirectArgumentsSize) ||
                (IsRectangleList(banks.UserConfig.PrimitiveType) &&
                    !_host.TakesIndirectIndexedRectangleListArguments(
                        state.Programs.VertexInput,
                        arguments.IndirectArgumentsAddress,
                        IndexedIndirectArgumentsSize,
                        arguments.UnboundedIndexBuffer ? uint.MaxValue : arguments.IndexCount))))
        {
            // The backend runs this program as a mesh pipeline, or this rectangle list as
            // patches, whose launch is sized from the very counts the GPU would have read;
            // they are read here instead, before any pass is open, so the draw still happens.
            // Read before Record: recording returns the record, and its state with it, to the pool.
            var resolvedPrograms = state.Programs;
            Record(record);
            using (CarryProgramsIntoCpuArgumentsDraw(banks, resolvedPrograms))
            {
                DrawIndexedWithCpuArguments(submitId, banks, in arguments);
            }

            return;
        }

        // The draw's programs are resolved, so whether the host rewrites its vertex order is known exactly here, and nothing
        // that cannot be undone has been recorded for it yet.
        if (ResolvedDrawRoutesForVertexOrderRewrite(banks, in state))
        {
            if (arguments.IndirectArgumentsAddress != 0)
            {
                // DrawIndexed left the draw's record on the GPU on a remembered answer that no longer holds (the code at the
                // pixel program's address changed without moving the registrations, PixelReadsVertexOrder): it starts again
                // with its record read on the CPU, as a routed draw. The interpreter keeps last-provoking and polygon-mode
                // draws out of indexed draw runs (GpuCommandInterpreter.TryDrawIndexedRun), so a run never gets here.
                if (offsets is not null)
                {
                    throw _host.Fatal("An indexed draw run needs its vertex order rewritten on the CPU.");
                }

                LearnPixelVertexOrder(banks, in state);
                Record(record);
                DrawIndexedWithCpuArguments(submitId, banks, in arguments, forVertexOrder: true);
                return;
            }

            if (expandedIndices is null && _host.NoteVertexOrderRead(arguments.IndexAddress, indexSize, indirect: false))
            {
                // The host rewrites these indices as it records the draw, and recorded GPU work may still write them: read
                // here, in stream order, they are the ones GPU work before the draw wrote (the read waits for it). Indices no
                // GPU work writes are left in guest memory, where the host reads them once.
                expandedLength = checked((int)indexSize);
                expandedIndices = ReadIndexBytes(arguments.IndexAddress, expandedLength, "rewrite", indexCount);
            }
        }

        var indexSource = new IndexSource(
            true,
            arguments.IndexAddress,
            expandedIndices is null ? null : RecordIndexData(expandedIndices, expandedLength),
            expandedIndices is null ? indexSize : (ulong)expandedLength,
            indexType);
        if (!ApplyProgramAdaptations(banks, in draw, ref state, new TargetlessDrawArguments(submitId, true, arguments, default), record))
        {
            TraceDisposition("adapted");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        TraceDrawState(submitId, banks, in draw, in state);
        var indirect = arguments.OffsetSource == DrawOffsetSource.IndirectArguments;
        // An offset the indirect packet passes in a named register is 0 in the arguments; a fetch the host replaced adds it
        // from that register (ResolveVertexOffset(0, ...) and ResolveInstanceOffset are 0 for a program that fetches itself).
        var vertexOffset = indirect
            ? arguments.BaseVertex + (arguments.BaseVertexInRegister ? ResolveVertexOffset(0, state.Programs.VertexInput) : 0)
            : ResolveVertexOffset(userConfig.IndexOffset, state.Programs.VertexInput) + arguments.BaseVertex;
        var emission = new DrawEmission(
            true,
            vertexOffset,
            0,
            indirect
                ? arguments.FirstInstance + (arguments.FirstInstanceInRegister ? ResolveInstanceOffset(state.Programs.VertexInput) : 0)
                : ResolveInstanceOffset(state.Programs.VertexInput),
            arguments.IndirectArgumentsAddress,
            arguments.UnboundedIndexBuffer ? uint.MaxValue : arguments.IndexCount,
            triangleListIndices);
        record.IndexedTrace = traceSample;
        record.PacketAddress = tracePacket;
        FillDraw(record, banks, in draw, ref state, topology, in emission, in indexSource, primitiveRestart, setBindDebug: true, setAutoDebug: false);
        // An indirect draw arrives here with its arguments address when the GPU reads them, and without it once
        // DrawIndexedWithCpuArguments read them.
        record.RepeatableArguments = indirect && expandedIndices is null && traceSample is null && !RenderTrace.Enabled && !MeshDrawTrace.Active &&
            state.Programs.MeshInput is null && state.Programs.VertexInput.Tessellation is null &&
            (GuestPrimitiveType)userConfig.PrimitiveType != GuestPrimitiveType.TriangleStrip &&
            (GuestIndexType)arguments.IndexTypeAndSize is GuestIndexType.Index16 or GuestIndexType.Index32;
        record.RepeatsCpuArguments = record.RepeatableArguments && arguments.IndirectArgumentsAddress == 0;
        if (offsets is not null && !record.WritesMemory && record.WriteStages == GpuPipelineStage.None && record.State.Programs.MeshInput is null &&
            SafeForRun(state.Programs.VertexInput.Stage.Program) &&
            (!state.PixelActive || SafeForRun(state.Programs.PixelInput.Stage.Program)))
        {
            record.IndirectOffsets = offsets;
            _recordedRun = true;
            foreach (uint offset in offsets)
                record.IndirectBytes = Math.Max(record.IndirectBytes, offset + (uint)IndexedIndirectArgumentsSize);
        }
        TraceDisposition("recorded");
        Record(record);
    }

    // A draw issued right after the template's draw under the same registers records the template's record with its own
    // arguments: index range, counts, offsets and indirect arguments address. Everything else a resolve derives from the
    // registers and from guest bytes the template's read log covers. False when the draw would leave the path the template
    // took; the caller then resolves it in full. A draw whose arguments the CPU reads reads its own here, as
    // DrawIndexedWithCpuArguments does, and records a skipped draw when they draw nothing.
    internal bool TryRepeatIndexed(ResolvedDraw template, ulong submitId, RegisterBanks banks, in DrawIndexedArguments arguments)
    {
        if (!template.RepeatableArguments || template.Kind != ResolvedDrawKind.Draw || template.Index.HostData is not null ||
            arguments.IndirectArgumentsAddress == 0 || arguments.OffsetSource != DrawOffsetSource.IndirectArguments ||
            RenderTrace.Enabled || MeshDrawTrace.Active || IndexedDrawTrace.Enabled ||
            arguments.StartInstanceUserData != template.State.StartInstanceUserData ||
            arguments.BaseVertexUserData != template.State.BaseVertexUserData || UsesMeshExecution(banks))
        {
            return false;
        }

        GpuIndexType indexType;
        ulong elementSize;
        switch ((GuestIndexType)arguments.IndexTypeAndSize)
        {
            case GuestIndexType.Index16:
                indexType = GpuIndexType.Uint16;
                elementSize = 2;
                break;
            case GuestIndexType.Index32:
                indexType = GpuIndexType.Uint32;
                elementSize = 4;
                break;
            default:
                return false;
        }

        if (indexType != template.Index.Type)
        {
            return false;
        }

        var drawn = arguments;
        if (CanDrawIndirectOnGpu(banks, in arguments))
        {
            if (template.RepeatsCpuArguments || arguments.IndexCount == 0 || arguments.InstanceCount == 0)
            {
                return false;
            }
        }
        else
        {
            if (!template.RepeatsCpuArguments || !TryReadCpuArguments(banks, submitId, in arguments, out drawn))
            {
                return false;
            }
        }

        var indexCount = drawn.IndexCount == 0 || drawn.InstanceCount == 0 ? 0 : ClampIndexCount(in drawn, elementSize, report: false);
        // A GPU-read record over an index range not mapped throughout resolves in full (DrawIndexedCore), which reads a
        // record the CPU knows and draws its own window.
        if (indexCount != drawn.IndexCount && drawn.IndirectArgumentsAddress != 0 &&
            (!_host.GuardsIndirectArguments || !_host.MayHoldGpuWrites(drawn.IndirectArgumentsAddress, IndexedIndirectArgumentsSize)))
        {
            return false;
        }

        if (indexCount == 0)
        {
            if (drawn.IndexCount != 0 && drawn.InstanceCount != 0)
            {
                ReportUnmappedIndices(in drawn);
            }

            var skipped = _pool.RentDraw();
            skipped.ResetBindings = true;
            Record(skipped);
            return true;
        }

        var vertexInput = template.State.Programs.VertexInput;
        var record = _pool.RentDraw();
        record.CopyFrom(template);
        record.ObjectId = banks.UserConfig.ObjectId;
        record.QuadCoverage = banks.Context.QuadCoverageOf(HostSamplesOf(ref template.State));
        record.Debug = new DebugInformation(RecordedOperation.DrawIndex, submitId, drawn.IndexCount, 0, 1, drawn.InstanceCount, drawn.IndexAddress);
        record.SubmitId = submitId;
        record.Draw = new DrawCall("DrawIndexed", RecordedOperation.DrawIndex, indexCount, drawn.InstanceCount, drawn.FirstInstance);
        record.Index = new IndexSource(true, drawn.IndexAddress, null, elementSize * indexCount, indexType);
        record.Emission = new DrawEmission(
            true,
            drawn.BaseVertex + (drawn.BaseVertexInRegister ? ResolveVertexOffset(0, vertexInput) : 0),
            0,
            drawn.FirstInstance + (drawn.FirstInstanceInRegister ? ResolveInstanceOffset(vertexInput) : 0),
            drawn.IndirectArgumentsAddress,
            // As DrawIndexedCore bounds it (the fork's IndirectIndexLimit); a repeatable draw expands no indices.
            drawn.UnboundedIndexBuffer ? uint.MaxValue : drawn.IndexCount);
        record.PacketAddress = drawn.PacketAddress;
        Record(record);
        return true;
    }

    public void DrawAuto(ulong submitId, RegisterBanks banks, in DrawAutoArguments arguments)
    {
        _drawMustExecute = arguments.MustExecute;
        NoteUnreadEmptyDraw();
        using var meshTrace = MeshDrawTrace.Begin(submitId, banks.Shader.Vertex.ExportAddress, banks.Context.ShaderStages);
        try
        {
            if (arguments.IndirectArgumentsAddress != 0)
            {
                var cpu = TracesIndirectArguments(banks) || !CanDrawAutoIndirectOnGpu(banks, in arguments) ||
                    TriangulatesFans(banks.UserConfig);
                var vertexOrder = !cpu && RoutesForVertexOrderRewrite(banks);
                if (cpu || vertexOrder)
                {
                    DrawAutoWithCpuArguments(submitId, banks, in arguments, vertexOrder);
                    return;
                }
            }

            DrawAutoCore(submitId, banks, in arguments);
        }
        catch (Exception exception) when (meshTrace is not null)
        {
            meshTrace?.Complete("failed");
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("failure", $"type={exception.GetType().Name} message={exception.Message}");
            throw;
        }
    }

    // A non-indexed draw takes its arguments on the GPU for the same primitives as an
    // indexed one, strips included (one that may be a metadata clear quad reads its count later,
    // MayBeMetadataClearQuad); legacy primitives, misaligned or unmapped arguments and natively
    // tessellated draws are drawn from their counts.
    private bool CanDrawAutoIndirectOnGpu(RegisterBanks banks, in DrawAutoArguments arguments)
    {
        var argumentsAddress = arguments.IndirectArgumentsAddress;
        // Mesh execution (the pipelines' MeshShadersSupported, never set on Metal) takes the arguments on the GPU only
        // through the host's indirect mesh command (SupportsIndirectMeshDraw); without it they are read here.
        if (UsesMeshExecution(banks))
        {
            return CanDrawMeshAutoIndirectOnGpu(banks, argumentsAddress);
        }

        if (Pipelines.ShaderPipelineCache.IsMergedTessellationMask(banks.Context.ShaderStages) ||
            (argumentsAddress & 0x3) != 0 || argumentsAddress > ulong.MaxValue - AutoIndirectArgumentsSize ||
            _host.ClampMappedSize(argumentsAddress, AutoIndirectArgumentsSize) != AutoIndirectArgumentsSize)
        {
            return false;
        }

        switch ((GuestPrimitiveType)banks.UserConfig.PrimitiveType)
        {
            case GuestPrimitiveType.PointList:
            case GuestPrimitiveType.LineList:
            case GuestPrimitiveType.LineStrip:
            case GuestPrimitiveType.TriangleList:
            // A strip that may be a metadata clear quad reads its count on the CPU later (MayBeMetadataClearQuad).
            case GuestPrimitiveType.TriangleStrip:
            case GuestPrimitiveType.TriangleFan:
            case GuestPrimitiveType.Polygon:
            case GuestPrimitiveType.RectangleList:
            case GuestPrimitiveType.RectangleListLegacy:
                return true;
            default:
                return false;
        }
    }

    // A mesh program of a point or triangle list reads the arguments of an automatic indirect
    // draw on the GPU, which derives its workgroup counts; every other mesh draw reads them here.
    private bool CanDrawMeshAutoIndirectOnGpu(RegisterBanks banks, ulong argumentsAddress)
    {
        if (!_host.SupportsIndirectMeshDraw ||
            (GuestPrimitiveType)banks.UserConfig.PrimitiveType is not (GuestPrimitiveType.PointList or GuestPrimitiveType.TriangleList) ||
            (argumentsAddress & 3) != 0 || argumentsAddress > ulong.MaxValue - AutoIndirectArgumentsSize)
        {
            return false;
        }

        return _host.ClampMappedSize(argumentsAddress, AutoIndirectArgumentsSize) == AutoIndirectArgumentsSize;
    }

    // Reads the indirect arguments now and draws from them, as the interpreter would have. forVertexOrder: read for the
    // host's vertex-order rewrite (NoteCpuArgumentsRead).
    private void DrawAutoWithCpuArguments(ulong submitId, RegisterBanks banks, in DrawAutoArguments arguments, bool forVertexOrder = false)
    {
        Span<byte> bytes = stackalloc byte[(int)AutoIndirectArgumentsSize];
        NoteCpuArgumentsRead(arguments.IndirectArgumentsAddress, AutoIndirectArgumentsSize, forVertexOrder);
        if (!_host.TryReadGuest(arguments.IndirectArgumentsAddress, bytes))
        {
            throw _host.Fatal($"The indirect draw arguments are unreadable: address=0x{arguments.IndirectArgumentsAddress:X16}.");
        }

        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes);
        TraceIndirectArguments(banks, submitId, arguments.IndirectArgumentsAddress, words);
        var resolved = arguments with
        {
            VertexCount = words[0],
            InstanceCount = words[1],
            FirstVertex = words[2],
            FirstInstance = words[3],
            IndirectArgumentsAddress = 0,
        };
        var empty = resolved.VertexCount == 0 || resolved.InstanceCount == 0;
        NoteExpectedEmptyDraw(empty);
        if (empty)
        {
            var skipped = _pool.RentDraw();
            skipped.ResetBindings = true;
            Record(skipped);
            return;
        }

        DrawAutoCore(submitId, banks, in resolved);
    }

    private void DrawAutoCore(ulong submitId, RegisterBanks banks, in DrawAutoArguments arguments)
    {
        if (MeshDrawTrace.Active)
            MeshDrawTrace.Write("selection", $"count={arguments.VertexCount} instances={arguments.InstanceCount} firstVertex={arguments.FirstVertex} firstInstance={arguments.FirstInstance} primitive={banks.UserConfig.PrimitiveType} geometry=0x{banks.Shader.Vertex.GeometryAddress:X16} hull=0x{banks.Shader.Vertex.HullAddress:X16} local=0x{banks.Shader.Vertex.LocalAddress:X16}");
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawExecutor);
        if (SharpEmu.HLE.Diagnostics.DiagDelay.WorkerDraw)
        {
            SharpEmu.HLE.Diagnostics.DiagDelay.Hit(SharpEmu.HLE.Diagnostics.DelaySite.WorkerDraw);
        }

        var record = _pool.RentDraw();
        record.Announce = true;
        record.Debug = new DebugInformation(RecordedOperation.DrawIndexAuto, submitId, arguments.VertexCount, 0, arguments.FirstVertex, arguments.InstanceCount, arguments.FirstInstance);
        record.SubmitId = submitId;
        if (arguments.OffsetSource == DrawOffsetSource.Packet && arguments.FirstInstance != 0)
        {
            throw _host.Fatal($"A packet automatic draw carries a first instance: firstInstance={arguments.FirstInstance}.");
        }

        var userConfig = banks.UserConfig;
        var shader = banks.Shader;
        // An indirect draw's counts are still on the GPU.
        if (arguments.IndirectArgumentsAddress == 0 && (arguments.VertexCount == 0 || arguments.InstanceCount == 0))
        {
            TraceDrawTargets(banks, "zero-count");
            Record(record);
            return;
        }

        if (ConsumesColorMetadataOperation(banks.Context) || TryResolveDepthStencilCopy(banks.Context, record))
        {
            ResolveColorFastClearElimination(banks, record);
            TraceDrawTargets(banks, "metadata-operation");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        if (HasValidVertexShader(shader) && IsEmulatedTessellation(banks, out var controlPoints, out var quadPatches))
        {
            if (arguments.IndirectArgumentsAddress != 0)
            {
                // The hull kernel's patches are counted from the draw's counts.
                _pool.Return(record);
                DrawAutoWithCpuArguments(submitId, banks, in arguments);
                return;
            }

            // The host runs the hull stage as a kernel and draws the patches itself
            // (RenderExecutor.TessellationEmulation.cs); the record only announces the draw.
            Record(record);
            var patchVertexOffset = (int)arguments.FirstVertex +
                (arguments.OffsetSource == DrawOffsetSource.IndirectArguments ? 0 : (int)userConfig.IndexOffset);
            var tessellated = new TessellatedDraw(arguments.VertexCount, arguments.InstanceCount, arguments.FirstInstance, patchVertexOffset);
            DrawTessellated(submitId, banks, in tessellated, controlPoints, quadPatches);
            TraceDrawTargets(banks, "tessellated");
            return;
        }

        if (Pipelines.ShaderPipelineCache.IsMergedTessellationMask(banks.Context.ShaderStages))
        {
            var tessellationVertexOffset = unchecked((int)arguments.FirstVertex +
                (arguments.OffsetSource == DrawOffsetSource.IndirectArguments ? 0 : (int)userConfig.IndexOffset));
            if (IsSupportedTessellation(banks))
            {
                DrawTessellation(submitId, banks, arguments.VertexCount, arguments.InstanceCount, 0, 0, tessellationVertexOffset, arguments.FirstInstance, record);
            }
            else Record(record);

            TraceDrawTargets(banks, "tessellation");
            return;
        }

        if (!HasValidVertexShader(shader))
        {
            TraceDrawTargets(banks, "missing-vertex-shader");
            Record(record);
            return;
        }

        if (IsUnsupportedGeometryStage(banks, new TargetlessDrawArguments(submitId, false, default, arguments)))
        {
            TraceDrawTargets(banks, "unsupported-geometry-stage");
            Record(record);
            return;
        }

        if (RenderTrace.Enabled)
        {
            RenderTrace.Write(
                $"DrawAuto submit={submitId} count=0x{arguments.VertexCount:X8} instances=0x{arguments.InstanceCount:X8} " +
                $"firstVertex=0x{arguments.FirstVertex:X8} firstInstance=0x{arguments.FirstInstance:X8}");
        }

        ValidateChangedDrawRegisters(banks);
        var draw = new DrawCall("DrawAuto", RecordedOperation.DrawIndexAuto, arguments.VertexCount, arguments.InstanceCount, arguments.FirstInstance);
        ref var state = ref record.State;
        state.SetDrawOffsets(arguments.StartInstanceUserData, arguments.BaseVertexUserData);
        if (!TryResolveDrawTargets(banks, in draw, ref state, record))
        {
            TraceDrawTargets(banks, "no-targets");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        record.TargetsResolved = true;
        if (!ResolveTopology(userConfig, out var topology))
        {
            TraceDrawDisposition(banks, in draw, "no-primitive-topology");
            TraceDrawTargets(banks, "no-topology");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        if (arguments.IndirectArgumentsAddress != 0 && TrySkipEmptyAutoDraw(banks, in arguments, record))
        {
            return;
        }

        ResolveShaderPrograms(banks, ref state, indirect: arguments.IndirectArgumentsAddress != 0);
        if (arguments.IndirectArgumentsAddress != 0 &&
            (_host.TakesTargetlessIndirectDrawArguments
                ? MayRetainTargetlessDraw(ref state)
                : state.ColorCount == 0 && !state.Depth.HasTarget))
        {
            // A retained draw is replayed later; it needs its counts.
            DrawAutoAgainWithCpuArguments(submitId, banks, in arguments, record);
            return;
        }

        if (arguments.IndirectArgumentsAddress != 0 &&
            (!_host.TakesIndirectDrawArguments(
                    state.Programs.Vertex, arguments.IndirectArgumentsAddress, AutoIndirectArgumentsSize) ||
                (IsRectangleList(banks.UserConfig.PrimitiveType) &&
                    !_host.TakesIndirectAutoRectangleListArguments(
                        state.Programs.VertexInput, arguments.IndirectArgumentsAddress, AutoIndirectArgumentsSize))))
        {
            // A mesh pipeline or a rectangle list drawn as patches may be sized from the
            // counts, so they are read here, before any pass is open.
            DrawAutoAgainWithCpuArguments(submitId, banks, in arguments, record);
            return;
        }

        if (arguments.IndirectArgumentsAddress != 0 &&
            (state.Programs.SolidClear is not null || (state.Programs.Available && MayBeMetadataClearQuad(banks, ref state))))
        {
            // A clear program stands in for the draw only when the draw has something to draw, and a metadata clear
            // quad is recognized from its count and positions.
            DrawAutoAgainWithCpuArguments(submitId, banks, in arguments, record);
            return;
        }

        if (arguments.IndirectArgumentsAddress != 0 && ResolvedDrawRoutesForVertexOrderRewrite(banks, in state))
        {
            // As in DrawIndexedCore: left on the GPU on a remembered answer that no longer holds; read on the CPU instead.
            LearnPixelVertexOrder(banks, in state);
            DrawAutoAgainWithCpuArguments(submitId, banks, in arguments, record, forVertexOrder: true);
            return;
        }

        var vertexInput = state.Programs.VertexInput;
        var pixelInput = state.Programs.PixelInput;
        var rectangleList = topology == GpuPrimitiveTopology.PatchList;
        if (rectangleList && vertexInput.Buffers.Length == 0 && vertexInput.Stage.Program?.ParameterExportMask == 0 && pixelInput.InputCount != 0)
        {
            if (RenderTrace.Enabled)
            {
                RenderTrace.Write(
                    $"DrawAuto skipped a rectangle list with no vertex parameter exports and pixel inputs: pixelInputs={pixelInput.InputCount} " +
                    $"pixel=0x{shader.Pixel.Address:X16} export=0x{shader.Vertex.ExportAddress:X16} geometry=0x{shader.Vertex.GeometryAddress:X16}");
            }

            TraceDrawTargets(banks, "rectangle-list-without-exports");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        if (!ApplyProgramAdaptations(banks, in draw, ref state, new TargetlessDrawArguments(submitId, false, default, arguments), record))
        {
            TraceDrawTargets(banks, "adapted");
            record.ResetBindings = true;
            Record(record);
            return;
        }

        TraceDrawState(submitId, banks, in draw, in state);
        var indirect = arguments.OffsetSource == DrawOffsetSource.IndirectArguments;
        // As for indexed draws: a named register's offset reaches a fetch the host replaced.
        var vertexOffset = indirect
            ? (int)arguments.FirstVertex + (arguments.FirstVertexInRegister ? ResolveVertexOffset(0, vertexInput) : 0)
            : ResolveVertexOffset(userConfig.IndexOffset, vertexInput) + (int)arguments.FirstVertex;
        var firstInstance = indirect
            ? arguments.FirstInstance + (arguments.FirstInstanceInRegister ? ResolveInstanceOffset(vertexInput) : 0)
            : ResolveInstanceOffset(vertexInput);
        if (TriangulatesFans(userConfig))
        {
            // The vertices are numbered from zero and the first vertex becomes the indexed
            // draw's vertex offset, so every vertex keeps its vertex id.
            if (arguments.IndirectArgumentsAddress != 0)
            {
                throw _host.Fatal("A triangle fan to convert to a triangle list still has its counts in guest memory.");
            }

            var vertices = SequentialVerticesScratch(arguments.VertexCount);
            var list = TriangulateFansScratch((GuestPrimitiveType)userConfig.PrimitiveType, vertices, restartIndex: null,
                banks.Context.RasterMode.ProvokingVertexLast);
            if (list.Length == 0)
            {
                record.ResetBindings = true;
                Record(record);
                return;
            }

            var wide = arguments.VertexCount > ushort.MaxValue;
            var bytes = ListIndexBytesScratch(list, wide, out var byteCount);
            var listSource = new IndexSource(true, 0, RecordIndexData(bytes, byteCount), (ulong)byteCount, wide ? GpuIndexType.Uint32 : GpuIndexType.Uint16);
            var listEmission = new DrawEmission(true, vertexOffset, 0, firstInstance, TriangleListIndices: (uint)list.Length);
            FillDraw(record, banks, in draw, ref state, GpuPrimitiveTopology.TriangleList, in listEmission, in listSource,
                primitiveRestart: false, setBindDebug: false, setAutoDebug: true);
            TraceDrawTargets(banks, "recorded");
            Record(record);
            return;
        }

        var emission = new DrawEmission(
            false,
            0,
            (uint)vertexOffset,
            firstInstance,
            arguments.IndirectArgumentsAddress);
        record.PacketAddress = arguments.PacketAddress;
        FillDraw(record, banks, in draw, ref state, topology, in emission, default, primitiveRestart: false, setBindDebug: false, setAutoDebug: true);
        TraceDrawTargets(banks, "recorded");
        Record(record);
    }

    // The draw turned out to need its counts here after its programs were resolved: its record is recorded as it stands, for
    // what acquiring its targets does, and the draw starts again from the counts with the programs it has
    // (RenderExecutor.ProgramCarry).
    private void DrawAutoAgainWithCpuArguments(ulong submitId, RegisterBanks banks, in DrawAutoArguments arguments, ResolvedDraw record,
        bool forVertexOrder = false)
    {
        LearnCpuCounts(banks);
        // Read before Record: recording returns the record, and its state with it, to the pool.
        var resolvedPrograms = record.State.Programs;
        Record(record);
        using (CarryProgramsIntoCpuArgumentsAutoDraw(banks, resolvedPrograms))
        {
            DrawAutoWithCpuArguments(submitId, banks, in arguments, forVertexOrder);
        }
    }

    private void FillDraw(ResolvedDraw record, RegisterBanks banks, in DrawCall draw, ref DrawState state, GpuPrimitiveTopology topology,
        in DrawEmission emission, in IndexSource indexSource, bool primitiveRestart, bool setBindDebug, bool setAutoDebug)
    {
        record.Kind = ResolvedDrawKind.Draw;
        var context = banks.ShareContext();
        var vertexInput = state.Programs.VertexInput;
        var pixelInput = state.Programs.PixelInput;
        // A draw without a pixel stage takes one that only drops pixels (ShaderProgramCache.EmptyPixel).
        state.PixelActive |= pixelInput.QuadDrop != QuadDrop.None;
        var pixelProgram = state.PixelActive ? pixelInput.Stage.Program : null;
        ReportQuadMask(context, in state);
        LearnPixelVertexOrder(banks, in state);
        var writeStages = GpuPipelineStage.None;
        if (HasBufferWrites(vertexInput.Stage))
        {
            writeStages |= state.Programs.MeshInput is not null ? GpuPipelineStage.MeshShaderBitExt
                : vertexInput.Tessellation is not null ? GpuPipelineStage.TessellationEvaluationShaderBit : GpuPipelineStage.VertexShaderBit;
        }

        // Storage images and device-address stores of the fragment stage count too: a tile-based
        // host defers their pass end (RenderRecorder.NoteFragmentWrites).
        if (state.PixelActive && DrawWritesMemory(pixelInput.Stage))
        {
            writeStages |= GpuPipelineStage.FragmentShaderBit;
        }

        record.Draw = draw;
        record.Topology = topology;
        record.PrimitiveRestart = primitiveRestart;
        record.PrimitiveType = (GuestPrimitiveType)banks.UserConfig.PrimitiveType;
        record.ObjectId = banks.UserConfig.ObjectId;
        record.QuadCoverage = context.QuadCoverageOf(HostSamplesOf(ref state));
        record.Emission = emission;
        record.Index = indexSource;
        record.Context = context;
        record.ContextStamp = banks.ContextStamp;
        record.DynamicStamp = banks.Stamp(RegisterStamp.ContextDynamic);
        record.TargetVersion = _drawResolution.TargetVersion;
        record.Dynamic = ResolveDynamicState(banks, in state, WrittenColorTargets(context, in state, pixelProgram), record.SubmitId, record.PacketAddress);
        if (record.Dynamic.DepthBiasPerFace && DrawWritesMemory(vertexInput.Stage))
        {
            // The host draws each face separately, which runs the vertex stage twice.
            throw _host.Fatal(
                "A draw whose front and back faces take different polygon offsets writes memory from its vertex stage: " +
                $"vertex=0x{vertexInput.Stage.Program?.Hash ?? 0:X16}.");
        }

        // WritesMemory is upstream's: a buffer store, or any use of memory outside the bound buffers (a device-address read
        // or write, a storage image), which keeps the draw out of resolve-ahead runs, offset runs and replays and lets the
        // deferral count device-address readers apart (ResolvePool.LearnDrawWrites). WritesGuestMemory: any store outside
        // the attachments, including call-record callees. The fork's stores-only test (DrawWritesMemory, a tile-based host
        // ends its pass for a store, not for a read) stays where the pass decisions are made (RenderExecutor.Adaptations,
        // RenderExecutor.Targets). The buffer descriptors of both active stages were validated above for WriteStages.
        record.WritesMemory = writeStages != GpuPipelineStage.None ||
            UsesNonBufferMemory(vertexInput.Stage.Program!) || (pixelProgram is not null && UsesNonBufferMemory(pixelProgram));
        record.WritesGuestMemory = writeStages != GpuPipelineStage.None ||
            StoresToNonBufferMemory(vertexInput.Stage.Program!) || (pixelProgram is not null && StoresToNonBufferMemory(pixelProgram));
        record.WriteStages = writeStages;
        record.SetBindDebug = setBindDebug;
        record.SetAutoDebug = setAutoDebug;
        record.MustExecute = _drawMustExecute;
        record.ResetBindings = true;
    }

    // A draw whose vertex order the host rewrites on the CPU (IRenderHost.RewritesVertexOrderOnCpu) needs its counts and,
    // when GPU work may still write them, its indices where it is recorded: an indirect one reads its arguments here
    // (DrawIndexedWithCpuArguments / DrawAutoWithCpuArguments, which wait for GPU work still writing them), and an indexed
    // one carries its indices as host data read in stream order when the host reports a pending GPU write over them
    // (IRenderHost.NoteVertexOrderRead). Only draws whose image the rewrite can change take that path
    // (VertexOrderRewriteChangesDraw); the rest keep their counts and indices on the GPU, as before the rewrite existed.
    // Before the draw's programs are resolved (an indirect draw's routing) the pixel program's answer is the one remembered
    // for its address and input registers (PixelReadsVertexOrder); once they are resolved it is the draw's own
    // (ResolvedDrawRoutesForVertexOrderRewrite), which restarts an indirect draw the remembered answer left on the GPU.
    private bool RoutesForVertexOrderRewrite(RegisterBanks banks) => RoutesForVertexOrderRewrite(banks, resolved: false, false);

    private bool ResolvedDrawRoutesForVertexOrderRewrite(RegisterBanks banks, in DrawState state) =>
        RoutesForVertexOrderRewrite(banks, resolved: true, ResolvedPixelReadsVertexOrder(in state));

    // The resolver worked the answer out from the decoded program and the draw's SPI_PS_INPUT_CNTL words
    // (PixelInputInfo.ReadsVertexOrder; true where it did not). No active pixel stage: nothing reads the order.
    private static bool ResolvedPixelReadsVertexOrder(in DrawState state) =>
        state.PixelActive && state.Programs.PixelInput.Stage.Program is not null && state.Programs.PixelInput.ReadsVertexOrder;

    private bool RoutesForVertexOrderRewrite(RegisterBanks banks, bool resolved, bool resolvedPixelReadsVertexOrder)
    {
        var mode = banks.Context.RasterMode;
        if (!_host.RewritesVertexOrderOnCpu || (!mode.ProvokingVertexLast && mode.PolygonMode == 0))
        {
            return false;
        }

        var mesh = UsesMeshExecution(banks);
        var tessellated = Pipelines.ShaderPipelineCache.IsMergedTessellationMask(banks.Context.ShaderStages) ||
            IsEmulatedTessellation(banks, out _, out _);
        if (mesh || tessellated || !ResolveTopology(banks.UserConfig, out var topology))
        {
            return false;
        }

        return VertexOrderRewriteChangesDraw(in mode, (GuestPrimitiveType)banks.UserConfig.PrimitiveType, topology,
            mesh, tessellated,
            !mode.ProvokingVertexLast ? false : resolved ? resolvedPixelReadsVertexOrder : PixelReadsVertexOrder(banks));
    }

    // Whether the host's rewrite (MetalRenderHost.PrimitiveRewriteOf) can change what a draw draws: point polygon mode
    // (each triangle's vertices drawn as points) always; the last provoking vertex only through a pixel program that reads
    // a flat, per-vertex or barycentric input (pixelReadsVertexOrder; null: not known yet, which routes). Point lists have
    // one vertex per primitive, rectangle lists are cornered by the host, mesh pipelines are ordered by the shared recorder
    // (MeshIndexAssembly) and tessellated draws return before any rewrite (DrawTessellated, DrawTessellation*), so none is
    // rewritten; wireframe (line) and fill polygon modes are drawn by the rasterizer.
    internal static bool VertexOrderRewriteChangesDraw(in RasterModeRegisters mode, GuestPrimitiveType primitive,
        GpuPrimitiveTopology topology, bool mesh, bool tessellated, bool? pixelReadsVertexOrder)
    {
        if (mesh || tessellated ||
            primitive is GuestPrimitiveType.None or GuestPrimitiveType.PointList || IsRectangleList((uint)primitive))
        {
            return false;
        }

        if (Pipelines.ShaderPipelineCache.ResolvePolygonMode(in mode, topology, rectangleList: false) == GpuPolygonMode.Point)
        {
            return true;
        }

        return mode.ProvokingVertexLast && pixelReadsVertexOrder != false;
    }

    // An indirect record read on the CPU is reported to the host once, under the reason it was read for: for the
    // vertex-order rewrite (IRenderHost.NoteVertexOrderRead, Metal's rewrite_cpu_reads/rewrite_cpu_waits), otherwise as an
    // indirect draw the GPU cannot take (NoteIndirectArgumentsReadOnCpu, indirect_cpu/indirect_cpu_waits). Each asks the
    // host whether GPU work still writes the record (on Metal a drain check and a range query).
    private void NoteCpuArgumentsRead(ulong address, ulong size, bool forVertexOrder)
    {
        if (forVertexOrder)
        {
            _host.NoteVertexOrderRead(address, size, indirect: true);
        }
        else
        {
            _host.NoteIndirectArgumentsReadOnCpu(address, size);
        }
    }

    // Whether the pixel program this draw runs reads a flat, per-vertex or barycentric input
    // (PixelInputInfo.ReadsVertexOrder, Gen5PixelInputMapping.ReadsVertexOrder), from the programs earlier draws with the
    // same pixel program address and input registers resolved (LearnPixelVertexOrder): an indirect draw's routing is decided
    // before its own programs are resolved. No pixel program: false. Not seen yet, or shader headers were registered since
    // (a registration can change the program at an address or its custom interpolation): null, which routes the draw.
    // The answer is a hint: code read raw at an address (no header) can change without a registration, so a false answer
    // can be stale. The draw's resolved answer decides in the end (ResolvedDrawRoutesForVertexOrderRewrite): a draw left on
    // the GPU whose program does read the order starts again on the CPU path, so the stale answer costs a second resolve,
    // not a wrong image. A stale true answer costs a CPU read of the record.
    private bool? PixelReadsVertexOrder(RegisterBanks banks)
    {
        if (banks.Shader.Pixel.Address == 0)
        {
            return false;
        }

        if (_pipelines.ProgramState.Registrations != _pixelVertexOrderRegistrations)
        {
            return null;
        }

        return _pixelVertexOrder.TryGetValue(PixelVertexOrderKeyOf(banks), out var reads) ? reads : null;
    }

    // Remembers whether this draw's pixel program reads the vertex order, for later draws with the same key. A key that
    // has been true once stays true (a draw that turns the same pixel program on, PixelStageWritesMemory, routes the rest
    // instead of restarting). Only header registrations clear what is remembered: the program cache's other stamps (content
    // epoch, device data, vertex tables) do not change a pixel program's inputs, and a stale answer is caught at resolution.
    private void LearnPixelVertexOrder(RegisterBanks banks, in DrawState state)
    {
        if (!_host.RewritesVertexOrderOnCpu || !banks.Context.RasterMode.ProvokingVertexLast || banks.Shader.Pixel.Address == 0)
        {
            return;
        }

        var registrations = _pipelines.ProgramState.Registrations;
        if (registrations != _pixelVertexOrderRegistrations)
        {
            _pixelVertexOrder.Clear();
            _pixelVertexOrderRegistrations = registrations;
        }

        var reads = ResolvedPixelReadsVertexOrder(in state);
        var key = PixelVertexOrderKeyOf(banks);
        if (reads || !_pixelVertexOrder.ContainsKey(key))
        {
            if (_pixelVertexOrder.Count >= MaxPixelVertexOrderEntries)
            {
                _pixelVertexOrder.Clear();
            }

            _pixelVertexOrder[key] = reads;
        }
    }

    private const int MaxPixelVertexOrderEntries = 4096;
    private readonly Dictionary<PixelVertexOrderKey, bool> _pixelVertexOrder = new();
    private long _pixelVertexOrderRegistrations;

    // What the answer depends on besides the program cache's state: the pixel program's address, SPI_PS_IN_CONTROL (the
    // input count), which SPI_PS_INPUT_CNTL_n words are written and their values (FLAT_SHADE, the parameter each input
    // reads), and whether the registers give the draw a pixel stage at all (HasActivePixelShader).
    private readonly record struct PixelVertexOrderKey(ulong Address, uint InputControl, uint Written, ulong Settings, bool Active);

    private PixelVertexOrderKey PixelVertexOrderKeyOf(RegisterBanks banks)
    {
        var shaderInterface = banks.Context.ShaderInterface;
        var settings = 14695981039346656037ul;
        foreach (var word in shaderInterface.PixelInterpolatorSettings)
        {
            settings = (settings ^ word) * 1099511628211ul;
        }

        return new PixelVertexOrderKey(banks.Shader.Pixel.Address, shaderInterface.PixelInputControl,
            shaderInterface.PixelInterpolatorWritten, settings, HasActivePixelShader(banks, _host.SupportsShaderStencilExport));
    }

    // Triangle fans, polygons and legacy quad lists, which a host without fans draws as
    // triangle lists (IRenderHost.DrawsTriangleFans).
    private bool TriangulatesFans(UserConfigRegisters userConfig) =>
        !_host.DrawsTriangleFans &&
        (GuestPrimitiveType)userConfig.PrimitiveType is
            GuestPrimitiveType.TriangleFan or GuestPrimitiveType.Polygon or GuestPrimitiveType.QuadListLegacy;

    private static uint IndexMask(GuestIndexType type) => type switch
    {
        GuestIndexType.Index8 => 0xFFu,
        GuestIndexType.Index16 => 0xFFFFu,
        _ => uint.MaxValue,
    };

    // The draw's guest indices, widened to 32 bits.
    private uint[] ReadGuestIndices(ulong indexAddress, uint indexCount, GuestIndexType type)
    {
        var stride = type switch
        {
            GuestIndexType.Index8 => 1,
            GuestIndexType.Index16 => 2,
            GuestIndexType.Index32 => 4,
            _ => throw _host.Fatal($"The index type and size is unknown: indexTypeAndSize={(uint)type}."),
        };
        var source = new byte[checked((int)indexCount * stride)];
        if (indexAddress == 0 || !_host.TryReadGuest(indexAddress, source))
        {
            throw _host.Fatal($"The fan index data is unreadable: address=0x{indexAddress:X16} count={indexCount}.");
        }

        var indices = new uint[indexCount];
        for (var index = 0; index < indices.Length; index++)
        {
            indices[index] = stride switch
            {
                1 => source[index],
                2 => BinaryPrimitives.ReadUInt16LittleEndian(source.AsSpan(index * 2)),
                _ => BinaryPrimitives.ReadUInt32LittleEndian(source.AsSpan(index * 4)),
            };
        }

        return indices;
    }

    // Vertex offset: the index offset register, or the embedded fetch scalar when that register is zero.
    public static int ResolveVertexOffset(uint indexOffset, VertexInputInfo vertexInput)
    {
        if (indexOffset != 0 || !vertexInput.FetchEmbedded)
        {
            return (int)indexOffset;
        }

        var program = vertexInput.Stage.Program ?? throw GpuFatal.Fatal("The embedded fetch vertex input has no program.");
        return (int)ReadUserDataScalar(program, vertexInput.Stage.Resources, program.VertexOffsetScalarRegister);
    }

    public static uint ResolveInstanceOffset(VertexInputInfo vertexInput)
    {
        if (!vertexInput.FetchEmbedded)
        {
            return 0;
        }

        var program = vertexInput.Stage.Program ?? throw GpuFatal.Fatal("The embedded fetch vertex input has no program.");
        return ReadUserDataScalar(program, vertexInput.Stage.Resources, program.InstanceOffsetScalarRegister);
    }

    private static uint ReadUserDataScalar(ShaderProgramInfo program, ResourceSnapshot resources, int scalarRegister)
    {
        if (scalarRegister >= (int)program.UserDataBase)
        {
            var index = (uint)scalarRegister - program.UserDataBase;
            if (index < resources.UserData.Length)
            {
                return resources.UserData[index];
            }
        }

        return 0;
    }

    private static bool HasValidVertexShader(ShaderProgramRegisters shader) => shader.Vertex.ExportAddress != 0;

    // Records active color-target bases with the draw's outcome for the image-clear trace.
    private void TraceDrawTargets(RegisterBanks banks, string disposition)
    {
        if (!Images.ImageClearTrace.Enabled) return;
        var context = banks.Context;
        for (var slot = 0u; slot < ContextRegisters.ColorTargetCount; slot++)
        {
            if (context.RenderTargetMaskForSlot(slot) == 0) continue;
            var address = context.ColorTargets[slot].BaseAddress;
            if (address != 0)
                _host.TraceDrawTarget(disposition, address, banks.Shader.Pixel.Address, banks.Shader.Vertex.ExportAddress);
        }
    }

    private static bool IsKnownGeometryOutputPrimitiveType(uint value) => value <= 4;

    // A tessellation configuration the bridge cannot express skips the draw, as an
    // unsupported geometry stage does, instead of stopping the emulator.
    private bool IsSupportedTessellation(RegisterBanks banks)
    {
        var shaderInterface = banks.Context.ShaderInterface;
        string? error = null;
        if (!_host.SupportsTessellation)
        {
            error = "the render host does not support native tessellation";
        }
        else if (!Gen5TessellationInfo.TryDecode(shaderInterface.TessellationFactorParameter, out var tessellation, out var factorError))
        {
            error = factorError;
        }
        else if (tessellation.Spacing == Gen5TessellationSpacing.PowerOfTwo)
        {
            error = "power-of-two partitioning needs factor conversion";
        }
        else if (!Gen5TessellationHullInfo.TryDecode(shaderInterface.LocalHullConfiguration, 0, out _, out var hullError))
        {
            error = hullError;
        }

        if (error is null)
        {
            return true;
        }

        if (Interlocked.Exchange(ref _tessellationWarningShown, 1) == 0)
        {
            Console.Error.WriteLine(
                $"Warning: the title uses an unsupported tessellation configuration; those draw calls are skipped. {error} " +
                $"tf_param=0x{shaderInterface.TessellationFactorParameter:X8} ls_hs_config=0x{shaderInterface.LocalHullConfiguration:X8}");
        }

        return false;
    }

    // Only the plain vertex path and the primitive-shader vertex path with default geometry state run.
    private bool IsUnsupportedGeometryStage(RegisterBanks banks, in TargetlessDrawArguments draw,
        DrawIndexedArguments? originalIndirectIndexedDraw = null)
    {
        var context = banks.Context;
        var shaderInterface = context.ShaderInterface;
        var vertex = banks.Shader.Vertex;
        var stages = context.ShaderStages;
        var autoDraw = !draw.Indexed;
        if (UsesMeshExecution(banks))
        {
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("gate", "accepted=true");
            return false;
        }
        var primitiveShaderVertexPath =
            IsPrimitiveShaderStageMask(stages) && vertex.ExportAddress != 0 &&
            (vertex.GeometryAddress == 0 ||
             (shaderInterface.GeometryMaxVerticesOut == 0 && IsKnownGeometryOutputPrimitiveType(shaderInterface.GeometryOutputPrimitiveType)));
        // A backend with mesh pipelines runs the merged ES/GS stage as it really is, so the
        // NGG setup registers that defeat the per-vertex path stop being rejections: the
        // primitive shader itself consumes the subgroup control and the output budget. That
        // includes a draw with the geometry stage enabled: Gen5 has no separate geometry
        // program, the GS half is the continuation of the merged program at the export
        // address, so a stored geometry address or output budget is no reason to refuse it.
        var primitiveShaderMeshPath =
            _pipelines.SupportsPrimitiveShaderMeshPipelines &&
            vertex.ExportAddress != 0 &&
            VgtShaderStages.SelectsPrimitiveShaderOnly(stages);
        var unsupportedStageMask = stages != 0 && !IsPrimitiveShaderStageMask(stages) && !primitiveShaderMeshPath;
        var unsupportedGeometryStage = vertex.ExportAddress != 0 && vertex.GeometryAddress != 0 &&
            !primitiveShaderVertexPath && !primitiveShaderMeshPath;
        var geometryRegisters = !primitiveShaderVertexPath && !primitiveShaderMeshPath &&
            ((shaderInterface.PrimitiveShaderSubgroupControl != 0 && shaderInterface.PrimitiveShaderSubgroupControl != 1) ||
             shaderInterface.GeometryMaxVerticesOut != 0 ||
             !IsKnownGeometryOutputPrimitiveType(shaderInterface.GeometryOutputPrimitiveType) ||
             shaderInterface.MaxOutputPerSubgroup > MaxOutputPerSubgroupLimit);
        if (!unsupportedStageMask && !unsupportedGeometryStage && !geometryRegisters)
        {
            return false;
        }

        _pipelines.DumpRejectedGraphics(banks, autoDraw);
        if (Interlocked.Exchange(ref _geometryWarningShown, 1) == 0)
        {
            Console.Error.WriteLine(
                "Warning: the title uses unsupported graphics pipelines; some draw calls were skipped. " +
                $"autoDraw={autoDraw} meshSupported={_pipelines.MeshShadersSupported} " +
                $"stages=0x{stages:X8} subgroup=0x{shaderInterface.PrimitiveShaderSubgroupControl:X8} " +
                $"maxOutput=0x{shaderInterface.MaxOutputPerSubgroup:X8} " +
                $"maxVerticesOut=0x{shaderInterface.GeometryMaxVerticesOut:X8} " +
                $"outputPrimitive=0x{shaderInterface.GeometryOutputPrimitiveType:X8} " +
                $"export=0x{vertex.ExportAddress:X16} geometry=0x{vertex.GeometryAddress:X16} " +
                $"hull=0x{vertex.HullAddress:X16} local=0x{vertex.LocalAddress:X16} " +
                $"unsupportedMask={unsupportedStageMask} unsupportedGeometry={unsupportedGeometryStage} " +
                $"unsupportedRegisters={geometryRegisters}.");
        }

        if (_dumpSkippedGraphics)
            _pipelines.RecordUnsupportedGraphics(vertex, context, banks.UserConfig, in draw, originalIndirectIndexedDraw);

        if (RenderTrace.Enabled && RenderTrace.GeometryStageSkip())
        {
            var geometryControl = banks.UserConfig.GeometryEngineControl;
            RenderTrace.Write(
                $"Skipping an unsupported geometry stage draw: stages=0x{stages:X8} primitiveGroup=0x{geometryControl.PrimitiveGroupSize:X4} " +
                $"vertexGroup=0x{geometryControl.VertexGroupSize:X4} subgroupControl=0x{shaderInterface.PrimitiveShaderSubgroupControl:X8} " +
                $"maxOutput=0x{shaderInterface.MaxOutputPerSubgroup:X8} maxVerticesOut=0x{shaderInterface.GeometryMaxVerticesOut:X8} " +
                $"outputPrimitive=0x{shaderInterface.GeometryOutputPrimitiveType:X8} export=0x{vertex.ExportAddress:X16} geometry=0x{vertex.GeometryAddress:X16}");
        }

        if (MeshDrawTrace.Active) MeshDrawTrace.Write("gate", $"accepted=false auto={autoDraw} supported={_pipelines.MeshShadersSupported}");
        return true;
    }

    private static bool PixelShaderHasDepthOrCoverageSideEffects(ShaderInterfaceRegisters shaderInterface, bool shaderStencilExport)
    {
        var control = shaderInterface.DepthShaderControl;
        // The export format describes data; it does not enable shader execution. STENCIL_EXPORT_ENABLE keeps the pixel stage
        // active whatever the host (the Metal translator exports the reference; StencilRefExportEnable is the same bit,
        // which upstream gates on shaderStencilExport).
        return control.KillEnable || control.DepthExportEnable || control.StencilExportEnable ||
               (shaderStencilExport && control.StencilRefExportEnable) ||
               control.MaskExportEnable || control.ExecuteOnHierFail || control.ExecuteOnNoop || shaderInterface.AlphaToMask;
    }

    private static bool HasActivePixelShader(RegisterBanks banks, bool shaderStencilExport)
    {
        var context = banks.Context;
        var shaderInterface = context.ShaderInterface;
        var hasColorOutput = (context.RenderTargetMask & shaderInterface.ColorShaderMask) != 0 ||
            Pipelines.ObjectIdOutput.SlotFor(context) != Pipelines.ObjectIdOutput.NoSlot;
        return banks.Shader.Pixel.Address != 0 &&
            (hasColorOutput || PixelShaderHasDepthOrCoverageSideEffects(shaderInterface, shaderStencilExport));
    }

    private const byte ColorModeEliminateFastClear = 2;
    private const byte ColorModeResolve = 3;
    private const byte ColorModeFmaskDecompress = 5;
    private const byte ColorModeDccDecompress = 6;

    // These modes run color metadata operations; the shader output is not a normal draw.
    public static bool ConsumesColorMetadataOperation(ContextRegisters context)
    {
        var mode = context.ColorControl.Mode;
        return mode is ColorModeEliminateFastClear or ColorModeFmaskDecompress or ColorModeDccDecompress;
    }

    // DI_PT_2D_RECTANGLE (7) and DI_PT_RECTLIST (17) are both rectangle lists: three
    // vertices per rectangle, the fourth corner completed by the rasterizer. The AGC
    // names them kRectList and kRectListLegacy, and they draw through the same path.
    private static bool IsRectangleList(uint primitiveType) =>
        (GuestPrimitiveType)primitiveType is GuestPrimitiveType.RectangleList or GuestPrimitiveType.RectangleListLegacy;

    public bool ResolveTopology(UserConfigRegisters userConfig, out GpuPrimitiveTopology topology)
    {
        topology = GpuPrimitiveTopology.PointList;
        switch ((GuestPrimitiveType)userConfig.PrimitiveType)
        {
            case GuestPrimitiveType.None:
                return false;
            case GuestPrimitiveType.PointList:
                topology = GpuPrimitiveTopology.PointList;
                break;
            case GuestPrimitiveType.LineList:
                topology = GpuPrimitiveTopology.LineList;
                break;
            case GuestPrimitiveType.LineStrip:
                topology = GpuPrimitiveTopology.LineStrip;
                break;
            case GuestPrimitiveType.TriangleList:
                topology = GpuPrimitiveTopology.TriangleList;
                break;
            case GuestPrimitiveType.TriangleFan:
            case GuestPrimitiveType.Polygon:
                topology = GpuPrimitiveTopology.TriangleFan;
                break;
            case GuestPrimitiveType.TriangleStrip:
                topology = GpuPrimitiveTopology.TriangleStrip;
                break;
            case GuestPrimitiveType.RectangleList:
            case GuestPrimitiveType.RectangleListLegacy:
                topology = GpuPrimitiveTopology.PatchList;
                break;
            case GuestPrimitiveType.QuadListLegacy:
                topology = GpuPrimitiveTopology.TriangleFan;
                break;
            default:
                throw _host.Fatal($"The primitive type is unknown: primitiveType={userConfig.PrimitiveType}.");
        }

        return true;
    }

    public bool ResolvePrimitiveRestart(RegisterBanks banks, GpuPrimitiveTopology topology, uint indexTypeAndSize)
    {
        var userConfig = banks.UserConfig;
        var control = userConfig.PrimitiveResetControl;
        if ((control & ~0x3u) != 0)
        {
            throw _host.Fatal($"The primitive reset control has unsupported bits: control=0x{control:X8}.");
        }

        if ((control & 0x1) == 0)
        {
            return false;
        }

        switch ((GuestPrimitiveType)userConfig.PrimitiveType)
        {
            case GuestPrimitiveType.LineStrip:
            case GuestPrimitiveType.TriangleFan:
            case GuestPrimitiveType.TriangleStrip:
                break;
            default:
                return false;
        }

        if (topology is not (GpuPrimitiveTopology.LineStrip or GpuPrimitiveTopology.TriangleStrip or GpuPrimitiveTopology.TriangleFan))
        {
            return false;
        }

        var indexMask = (GuestIndexType)indexTypeAndSize switch
        {
            GuestIndexType.Index8 => 0xFFu,
            GuestIndexType.Index16 => 0xFFFFu,
            GuestIndexType.Index32 => 0xFFFF_FFFFu,
            _ => throw _host.Fatal($"The index type and size is unknown: indexTypeAndSize={indexTypeAndSize}."),
        };
        var resetIndex = banks.Context.PrimitiveResetIndex;
        if ((control & 0x2) != 0 && (resetIndex & ~indexMask) != 0)
        {
            return false;
        }

        return true;
    }

    private static bool RequiresMeshExecution(uint stages) =>
        (stages & 0x20u) != 0 || (stages & 0x0200203Fu) == 0x2000u || IsNggExportPrimitiveShader(stages);

    internal static bool IsNggExportPrimitiveShader(uint stages) =>
        (stages & ~(VgtShaderStagesWaveSizeBits | VgtShaderStagesMaxPrimitiveGroupsInWaveMask)) ==
        (VgtShaderStagesPrimitiveGeneration | VgtShaderStagesExportStageReal);

    private const uint TessellationStageBits = 0x7u;

    // Whether the draw's vertex stage is a vertex program of its own: no tessellation, and no mesh stage the guest asks for.
    internal static bool RunsPlainVertexProgram(uint stages) =>
        (stages & TessellationStageBits) == 0 && !RequiresMeshExecution(stages);

    private bool UsesMeshExecution(RegisterBanks banks) =>
        _pipelines.MeshShadersSupported && RequiresMeshExecution(banks.Context.ShaderStages) &&
        banks.Shader.Vertex.ExportAddress != 0 &&
        (banks.Context.ShaderStages & TessellationStageBits) == 0;

    private void ValidateChangedDrawRegisters(RegisterBanks banks)
    {
        var resolution = _drawResolution;
        var contextStamp = banks.ContextStamp;
        var userConfigStamp = banks.Stamp(RegisterStamp.UserConfig);
        if (resolution.ValidatedContextStamp == contextStamp && resolution.ValidatedUserConfigStamp == userConfigStamp)
        {
            return;
        }

        ValidateDrawRegisters(banks);
        resolution.ValidatedContextStamp = contextStamp;
        resolution.ValidatedUserConfigStamp = userConfigStamp;
    }

    private void ResolveShaderPrograms(RegisterBanks banks, ref DrawState state, bool indexed = false, bool indirect = false)
    {
        if (state.Programs is not null)
        {
            return;
        }

        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawProgramResolution);
        var inputs = GraphicsProgramInputs.Create();
        Span<ColorComponentMap> targetExportMapping = inputs.Mapping;
        foreach (ref readonly var color in DrawState.BoundColors(ref state))
        {
            targetExportMapping[(int)color.Slot] = color.Resolution.ExportMapping;
        }

        inputs.Indexed = indexed;
        inputs.PixelActive = state.PixelActive;
        inputs.TriangleList = AssemblesTriangleList(banks);
        inputs.DepthBound = state.Depth.HasTarget;
        inputs.DepthAspectBound = state.Depth.HasTarget &&
            (ViewFormatRules.FullAspects(state.Depth.Target.Target.Format) & GpuImageAspect.DepthBit) != 0;
        inputs.StencilAspectBound = state.Depth.HasTarget &&
            (ViewFormatRules.DepthAspects(state.Depth.Target.Target.Format) & GpuImageAspect.StencilBit) != 0;
        inputs.StartInstanceUserData = state.StartInstanceUserData;
        inputs.BaseVertexUserData = state.BaseVertexUserData;
        // An indirect mesh draw is launched by the task stage (MeshTaskLaunch) when the device has one.
        inputs.TaskLaunch = indirect && MeshTaskLaunch.Launches(indexed) && UsesMeshExecution(banks);
        // How the pixel program reads its sample inputs (upstream's DrawSampleShading); part of the inputs a prefetched
        // resolution must match, and passed to IShaderPipelineProvider.GetGraphicsPrograms by ResolveGraphicsPrograms.
        inputs.SampleShading = SampleShadingOf(banks, ref state);
        if (TryTakeCarriedPrograms(banks, in inputs, ref state))
        {
            return;
        }

        // Read before the take and before a resolution: a program state that moves after this read (the take checks the job's
        // against the state at the take) leaves the carry a stale stamp, so it refuses.
        var programState = ProgramState;
        if (Prefetch is { } prefetch && prefetch.TryTakeGraphics(banks, in inputs, out var prefetched))
        {
            state.Programs = prefetched;
            NoteResolvedPrograms(banks, in inputs, programState, prefetched);
            return;
        }

        using var resolveScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramSynchronousResolution);
        var resolveStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        state.Programs = ResolveGraphicsPrograms(banks, in inputs);
        NoteResolvedPrograms(banks, in inputs, programState, state.Programs);
        Interlocked.Add(ref _synchronousResolveTicks, System.Diagnostics.Stopwatch.GetTimestamp() - resolveStarted);
        Interlocked.Increment(ref _synchronousResolves);
    }

    // The color attachments hold fewer samples than the depth attachment (RenderRecorder.AcquireAttachments sets ColorSamples
    // for the same case): the draw shades once per pixel, so its pixel program must not read the sample id.
    private static DrawSampleShading SampleShadingOf(RegisterBanks banks, ref DrawState state) =>
        SampleShadingOf(banks, state.ColorCount != 0 ? state.Colors[0].Resolution.Samples : 0,
            state.Depth.HasTarget ? state.Depth.Target.Target.Samples : 0);

    // The samples the host rasterizes for the draw: those of its attachments.
    private static uint HostSamplesOf(ref DrawState state) =>
        HostSamplesOf(state.ColorCount != 0 ? state.Colors[0].Resolution.Samples : 0, state.Depth.HasTarget ? state.Depth.Target.Target.Samples : 0);

    private static uint HostSamplesOf(uint colorSamples, uint depthSamples) => Math.Max(1u, Math.Max(colorSamples, depthSamples));

    // The same from the first bound color's sample count and the depth target's (0 for none), which ProgramInputsOf
    // derives from the registers alone.
    internal static DrawSampleShading SampleShadingOf(RegisterBanks banks, uint colorSamples, uint depthSamples)
    {
        var mixed = colorSamples != 0 && depthSamples != 0 && colorSamples < depthSamples;
        var context = banks.Context;
        var rasterSamples = HostSamplesOf(colorSamples, depthSamples);
        // PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE is bit 16; PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES is a log2.
        var aaSamples = 1u << Math.Min((int)context.AntialiasingConfig.SampleCountLog2, 4);
        var readsSampleZero = PixelSampleZero.ReadsSampleZero(aaSamples, rasterSamples, mixed, ((context.ScanModeControl1 >> 16) & 1) != 0);
        var shaderInterface = context.ShaderInterface;
        var sampleZero = PixelSampleZero.Create(readsSampleZero, context.SampleLocations.Locations,
            shaderInterface.PixelInputAddress, shaderInterface.PixelInputEnable, shaderInterface.BarycentricControl);
        if (sampleZero != 0 && SharpEmu.HLE.BranchPathCounters.Enabled)
            SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.SampleZeroDraws);
        return new DrawSampleShading(mixed, sampleZero, context.QuadDropOf(rasterSamples));
    }

    private static long _synchronousResolveTicks;
    private static long _synchronousResolves;

    /// <summary>Graphics program resolutions the drawing thread made itself, and their time, since the last call.</summary>
    public static (long Count, double Milliseconds) TakeSynchronousResolveCounters() =>
        (Interlocked.Exchange(ref _synchronousResolves, 0),
            Interlocked.Exchange(ref _synchronousResolveTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);

    private static void TraceDrawState(ulong submitId, RegisterBanks banks, in DrawCall draw, in DrawState state)
    {
        if (!RenderTrace.Enabled)
        {
            return;
        }

        var shader = banks.Shader;
        var colorAddress = state.ColorCount != 0 ? state.Colors[0].Resolution.BaseAddress : 0;
        var colorWidth = state.ColorCount != 0 ? state.Colors[0].Resolution.Extent.Width : 0;
        var colorHeight = state.ColorCount != 0 ? state.Colors[0].Resolution.Extent.Height : 0;
        var depth = state.Depth.HasTarget ? state.Depth.Target : default;
        ref readonly var viewport = ref banks.Context.ScreenViewport.Primary;
        var clip = banks.Context.Clip;
        RenderTrace.Write(
            $"DrawState seq={RenderTrace.NextSequence()} submit={submitId} name={draw.Name} export=0x{shader.Vertex.ExportAddress:X16} " +
            $"pixel=0x{shader.Pixel.Address:X16} pixelActive={state.PixelActive} count={draw.Count} instances={draw.InstanceCount} " +
            $"colors={state.ColorCount} color=0x{colorAddress:X10}:{colorWidth}x{colorHeight} targetMask=0x{banks.Context.RenderTargetMask:X8} " +
            $"depth=0x{depth.Target.DepthAddress:X10}:{depth.Target.Width}x{depth.Target.Height}:{(int)depth.Target.Format} " +
            $"depthState={(depth.State.DepthTestEnabled ? 1 : 0)}/{(depth.State.DepthWriteEnabled ? 1 : 0)}/{(int)depth.State.DepthCompare} " +
            $"viewportTransform=0x{banks.Context.ScreenViewport.TransformControl:X8} directXClip={clip.DirectXClipSpace} " +
            $"clipDisabled={clip.ClipDisable} nearClipDisabled={clip.NearZClipDisable} farClipDisabled={clip.FarZClipDisable} " +
            $"zScale={viewport.ZScale:R} zOffset={viewport.ZOffset:R} zBounds={viewport.MinDepth:R}/{viewport.MaxDepth:R} " +
            $"hostDepthRange={viewport.ZOffset - (clip.DirectXClipSpace ? 0f : viewport.ZScale):R}/{viewport.ZScale + viewport.ZOffset:R}");
    }
}
