// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Agc;

// This partial connects the command interpreter's host to draw and dispatch translation.
public static partial class AgcExports
{
    private static readonly bool _traceFramePackets = string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_FRAME_PACKETS"),
        "1",
        StringComparison.Ordinal);

    internal sealed record RetainedTargetlessDraw(RegisterBanks Banks, TargetlessDrawArguments Arguments);

    // A draw or dispatch the translation deferred, with the banks it was issued under.
    public abstract record DeferredWork
    {
        public virtual bool IsDispatch => false;

        // Known, where it is handed over, to store in no guest memory but the images it draws into (StorelessPrograms).
        public virtual bool StoresNoGuestMemory => false;

        public virtual int CostKind => IsDispatch ? Diagnostics.ItemCostTally.Dispatch : Diagnostics.ItemCostTally.ResolvedDraw;
    }

    // A guest cache flush in stream order, recorded by whichever thread records its neighbours.
    internal sealed record GlobalBarrierWork : DeferredWork
    {
        public static readonly GlobalBarrierWork Instance = new();

        public override int CostKind => Diagnostics.ItemCostTally.Barrier;
    }

    // Takes the deferred work of a command stream interpreted on its own thread.
    public interface IDeferredWorkSink
    {
        // True on the thread that interprets the stream; elsewhere the translation runs work itself.
        bool IsProducerThread { get; }

        // The non-draw items handed over so far; a prefetched draw's resolution waits until they ran.
        long Gate => 0;

        // The sequence the next item takes; a sink that does not number its items keeps it at zero.
        long NextSequence => 0;

        long EnqueueDeferred(DeferredWork work, bool isDraw);

        // Whether it runs its items in the order it was given them, and counts them: what an item held is used again once
        // it has run (StreamObjects).
        bool CountsItems => false;

        // The items handed over so far, and how many of them have run; nothing reads one of those again.
        long QueuedItems => 0;

        long RanItems => 0;

        // The non-draw items handed over so far up to the last that is not a dispatch (nor a collector call the
        // resolutions look ahead of): a dispatch's program may resolve once they ran, while the dispatches after them
        // still wait (ParallelProgramPrefetch.SubmitCompute, LooksAheadOfCollects).
        long DispatchGate => Gate;

        // A dispatch whose program a job submitted just before it resolves: the item waits for the jobs before that
        // one, not for its own, which the dispatch takes or resolves itself where it runs.
        long EnqueueDeferredDispatch(DeferredWork work, bool hasJob) => EnqueueDeferred(work, isDraw: false);

        void WaitPending(long sequence)
        {
        }

        void NoteKnownWrite(KnownGpuWrite known, long sequence)
        {
        }

        // Host-visible bytes a dispatch copies on the device: a host that keeps both sides' memory apart mirrors them.
        void NoteDeviceCopy(ulong destination, ulong source, ulong bytes, long sequence)
        {
        }

        // A metadata (DCC/HTILE/CMASK) clear, fill or copy at this sequence; a later sample of that range waits for it.
        // The Vulkan command thread records these (LatestPendingMetadataWrite); the Metal deferred thread does not yet.
        void NoteMetadataWrite(long sequence, ulong address, ulong size)
        {
        }
    }

    // The snapshots the submit-time prepass captured for one submission.
    private sealed record SubmittedGeometrySnapshots(
        Dictionary<ulong, SubmittedIndexSnapshot>? IndexSnapshots,
        Dictionary<ulong, SubmittedVertexSnapshot>? VertexSnapshots);

    // The host that runs the current slice on this thread; the compute fast paths write through it.
    [ThreadStatic]
    private static ICommandStreamHost? _activeCommandStreamHost;

    internal enum GeometrySnapshotDecision
    {
        None,
        Accepted,
        Rejected,
    }

    // What the last draw decided about its retained geometry; tests read it.
    internal static GeometrySnapshotDecision LastGeometrySnapshotDecisionForTests { get; private set; }

    internal static IReadOnlyDictionary<uint, uint> GetGeometryCaptureRegistersForTests(ICpuMemory memory) =>
        new Dictionary<uint, uint>(_submittedGpuStates.GetValue(CanonicalMemory(memory), static _ => new SubmittedGpuState()).GeometryCapture.ShRegisters);

    internal static ShaderRegisterMirror GetExecutedShaderRegistersForTests(ICpuMemory memory) =>
        _submittedGpuStates.GetValue(CanonicalMemory(memory), static _ => new SubmittedGpuState()).Graphics.ShRegisters;

    // Builds the snapshots of one draw as the prepass would, for tests of the execution-time check.
    internal static object CreateGeometrySnapshotsForTests(
        ulong packetAddress,
        uint indexSize,
        ulong indexAddress,
        uint indexCount,
        uint instanceCount,
        (uint Offset, uint Value)[] shaderRegisters,
        SubmittedVertexData? vertexData = null,
        ulong exportShaderAddress = 0)
    {
        var capture = new GeometryCaptureFingerprint(
            indexSize,
            indexAddress,
            indexCount,
            0,
            instanceCount,
            RecordShaderRegisters(shaderRegisters.ToDictionary(static entry => entry.Offset, static entry => entry.Value)));
        return new SubmittedGeometrySnapshots(
            null,
            new Dictionary<ulong, SubmittedVertexSnapshot>
            {
                [packetAddress] = new SubmittedVertexSnapshot(exportShaderAddress, vertexData, capture),
            });
    }

    // A snapshot is used only when the state it was captured under is the state the draw runs with.
    private static bool IsCaptureStateCurrent(
        GeometryCaptureFingerprint capture,
        SubmittedDcbState state,
        bool indexed,
        ulong indexAddress,
        uint count,
        uint instanceCount)
    {
        if (capture.IndexCount != count)
        {
            DcbSubmissionProfile.RecordCaptureRejection("count", capture.IndexCount, count);
            return false;
        }

        if (capture.InstanceCount != instanceCount)
        {
            DcbSubmissionProfile.RecordCaptureRejection("instances", capture.InstanceCount, instanceCount);
            return false;
        }

        if (indexed &&
            (capture.IndexSize != state.IndexSize || capture.IndexAddress != indexAddress || capture.DrawIndexOffset != state.DrawIndexOffset))
        {
            if (capture.IndexSize != state.IndexSize)
            {
                DcbSubmissionProfile.RecordCaptureRejection("index_size", capture.IndexSize, state.IndexSize);
            }
            else if (capture.IndexAddress != indexAddress)
            {
                DcbSubmissionProfile.RecordCaptureRejection("index_address", capture.IndexAddress, indexAddress);
            }
            else
            {
                DcbSubmissionProfile.RecordCaptureRejection("index_offset", capture.DrawIndexOffset, state.DrawIndexOffset);
            }
            return false;
        }

        // Checked per draw: the usual match is decided without building the live list; a
        // mismatch takes the path below, which names the rejection.
        if (ShaderRegistersMatch(state.ShRegisters, capture.ShaderRegisters))
        {
            return true;
        }

        var live = RecordShaderRegisters(state.ShRegisters);
        if (live.Length != capture.ShaderRegisters.Length)
        {
            DcbSubmissionProfile.RecordCaptureRejection("register_count", (ulong)capture.ShaderRegisters.Length, (ulong)live.Length);
            return false;
        }

        for (var index = 0; index < live.Length; index++)
        {
            if (live[index].Key != capture.ShaderRegisters[index].Key || live[index].Value != capture.ShaderRegisters[index].Value)
            {
                if (live[index].Key != capture.ShaderRegisters[index].Key)
                {
                    DcbSubmissionProfile.RecordCaptureRejection("register_offset", capture.ShaderRegisters[index].Key, live[index].Key);
                }
                else
                {
                    DcbSubmissionProfile.RecordCaptureRejection($"register_{live[index].Key:X}", capture.ShaderRegisters[index].Value, live[index].Value);
                }

                return false;
            }
        }

        return true;
    }

    internal static CommandStreamTranslation CreateCommandStreamTranslation(ICpuMemory memory, ICommandStreamHost host) =>
        new(memory, host);

    // Translates the draws, dispatches, resets and flips of one interpreter host thread.
    public sealed partial class CommandStreamTranslation : IDisposable
    {
        private readonly ICommandStreamHost _host;
        private readonly CpuContext _context;
        private readonly SubmittedGpuState _gpuState;
        private SubmittedDcbState? _current;
        private int _currentQueueId;
        internal bool PostingGraphics => _currentQueueId == 0;
        private readonly ShaderPipelineCache? _pipelines;
        private readonly RenderExecutor? _executor;
        private readonly RenderRecorder? _recorder;
        private readonly RecordPool? _pool;
        private readonly bool _retainsTargetlessDraws;

        internal CommandStreamTranslation(ICpuMemory memory, ICommandStreamHost host, bool? recycleLocalDraws = null)
        {
            _host = host;
            _recycleLocalDraws = recycleLocalDraws ?? LocalDrawReuseEnabled;
            _retainsTargetlessDraws = ShaderFrontendOf(memory)?.RetainsTargetlessDraws ?? true;
            _context = new CpuContext(memory, Generation.Gen5);
            _gpuState = _submittedGpuStates.GetValue(CanonicalMemory(memory), static _ => new SubmittedGpuState());
            if (host.RenderHost is { } renderHost && host is IShaderPipelineHost pipelineHost)
            {
                _pipelines = new ShaderPipelineCache(_context, pipelineHost, GuestGpu.Current, CreateShaderHeaderRegistry(_context));
                var pool = new RecordPool();
                _pool = pool;
                _executor = new RenderExecutor(renderHost, _pipelines, new ExecutorSink(this), pool: pool);
                _recorder = new RenderRecorder(renderHost, _pipelines, RenderExecutor.DefaultStrictDrawResources, _executor.PendingWrites, pool);
                // A host that answers reads from another thread (Metal) takes whole draws and dispatches
                // through the sink and resolves them where they run, with their programs prefetched.
                if (host is IConcurrentResolveHost concurrentHost)
                {
                    _defersWholeWork = true;
                    if (concurrentHost.ResolvesConcurrently)
                    {
                        _parallel = new ParallelProgramPrefetch(_executor, renderHost, concurrentHost);
                        _executor.Prefetch = _parallel;
                        _prefetchesDispatches = concurrentHost.PrefetchesDispatches;
                        _dispatchesCrossDispatches = concurrentHost.PrefetchedDispatchesCrossDispatches;
                        _drawsCrossDispatches = concurrentHost.PrefetchedDrawsCrossDispatches &&
                            _parallel.LookaheadMode != ParallelProgramPrefetch.DrawLookaheadMode.Off;
                        if (_prefetchesDispatches || _drawsCrossDispatches)
                        {
                            _recorder.DispatchEffect = _parallel.NoteDispatchEffect;
                        }
                    }
                }
            }
        }

        internal IndirectArgumentWindow? IndirectArguments => _executor?.IndirectArguments;
        internal PendingGpuWrites? PendingWrites => _executor?.PendingWrites;

        // The context bank of the queue whose slice runs now; the Metal host rebuilds its records from it.
        public ContextRegisters? CurrentContextRegisters => _current?.TypedRegisters?.Context;

        public SubmittedVertexData? FindSubmittedVertexData(VertexInputInfo input)
        {
            var snapshot = _current?.CurrentVertexSnapshot;
            if (snapshot?.Data is not { } data || snapshot.ExportShaderAddress != input.Stage.ShaderBase || !data.Matches(input))
            {
                DcbSubmissionProfile.RecordVertexSnapshot(snapshot is not null, matched: false);
                return null;
            }

            DcbSubmissionProfile.RecordVertexSnapshot(available: true, matched: true);
            return data;
        }

        private RegisterBanks RequireTypedRegisters(SubmittedDcbState state) =>
            state.TypedRegisters ?? throw _host.Fatal($"The queue state has no typed register banks: queue={state.QueueName} submission={state.ActiveSubmissionId}.");

        // The words of every bound color target, so a flip can replay a retained draw into the display buffer.
        private static void RecordKnownColorTargets(SubmittedDcbState state, RegisterBanks banks)
        {
            var stamp = banks.Stamp(RegisterStamp.ColorTargets);
            if (stamp != 0 && stamp == state.KnownColorTargetStamp) return;
            // The mask and all slot words share this stamp. Publish it only after updating the whole table.
            state.KnownColorTargetStamp = 0;
            var context = banks.Context;
            uint mask = context.RenderTargetMask;
            for (int slot = 0; mask != 0; slot++, mask >>= 4)
            {
                if ((mask & 0xf) == 0) continue;
                ref readonly var words = ref context.ColorTargets[slot];
                if (words.BaseAddress != 0)
                {
                    state.KnownColorTargets[words.BaseAddress] = words;
                }
            }
            state.KnownColorTargetStamp = stamp;
        }

        private sealed record PendingDraw : DeferredWork
        {
            public ulong SubmitId;
            public SubmittedDcbState State = null!;
            public RegisterBanks Banks = null!;
            // Which snapshot Banks was when the draw was queued (RegisterBanks.VerifySnapshot).
            public long BanksSerial;
            public bool Indexed;
            public DrawIndexedArguments IndexedArguments;
            public DrawAutoArguments AutoArguments;
            public SubmittedVertexSnapshot? VertexSnapshot;
            public SubmittedIndexSnapshot? IndexSnapshot;
            public ParallelProgramPrefetch.Job? Job;
            // An indexed draw run's indirect offsets (TryDrawIndexedRun), or null for one draw.
            public uint[]? IndirectOffsets;
            // Its packet's indirect-argument window (RenderExecutor.DeferredArguments).
            public RenderExecutor.DeferredArgumentWindow Arguments;
            // The recipe its resolved record completes (DirectDraws.Complete), or null.
            public Gpu.Direct.DirectCandidate? Candidate;
            public bool Storeless;

            public override bool StoresNoGuestMemory => Storeless;
        }

        // Only the interpreter/render thread's local queue owns reusable wrappers. A sink
        // may retain work on another thread, so its wrappers are never taken from or returned
        // to this cache. Draw snapshots and resolver jobs themselves are never recycled.
        private static readonly bool LocalDrawReuseEnabled =
            Environment.GetEnvironmentVariable("SHARPEMU_LOCAL_DRAW_REUSE") == "1";
        private const int MaximumSpareLocalDraws = 256;
        private readonly bool _recycleLocalDraws;
        private readonly Stack<PendingDraw> _spareLocalDraws = new();

        private PendingDraw TakePendingDraw(bool producing, ulong submitId, SubmittedDcbState state,
            RegisterBanks banks, bool indexed, in DrawIndexedArguments indexedArguments,
            in DrawAutoArguments autoArguments, ParallelProgramPrefetch.Job? job)
        {
            var draw = producing ? (PendingDraw?)_objects?.Take(_objects.Draws) ?? new PendingDraw()
                : _recycleLocalDraws && _spareLocalDraws.TryPop(out var spare)
                ? spare : new PendingDraw();
            draw.SubmitId = submitId;
            draw.State = state;
            draw.Banks = banks;
            draw.BanksSerial = banks.SnapshotSerial;
            draw.Storeless = false;
            draw.Indexed = indexed;
            draw.IndexedArguments = indexedArguments;
            draw.AutoArguments = autoArguments;
            draw.VertexSnapshot = state.CurrentVertexSnapshot;
            draw.IndexSnapshot = state.CurrentIndexSnapshot;
            draw.Job = job;
            draw.IndirectOffsets = null;
            draw.Arguments = default;
            draw.Candidate = null;
            return draw;
        }

        private void ReturnLocalDraw(PendingDraw draw)
        {
            if (!_recycleLocalDraws || _spareLocalDraws.Count >= MaximumSpareLocalDraws) return;
            // Execution has finished and restored the current queue/prefetch state. Clear
            // every payload, including on failure, before retaining the empty wrapper.
            draw.SubmitId = 0;
            draw.State = null!;
            draw.Banks = null!;
            draw.Indexed = false;
            draw.IndexedArguments = default;
            draw.AutoArguments = default;
            draw.VertexSnapshot = null;
            draw.IndexSnapshot = null;
            draw.Job = null;
            draw.IndirectOffsets = null;
            draw.Arguments = default;
            draw.Candidate = null;
            _spareLocalDraws.Push(draw);
        }

        private sealed record PendingDispatch : DeferredWork
        {
            public ulong SubmitId;
            public SubmittedDcbState State = null!;
            public RegisterBanks Banks = null!;
            public long BanksSerial;
            public uint GroupsX;
            public uint GroupsY;
            public uint GroupsZ;
            public uint DispatchInitiator;
            public ulong IndirectArgumentsAddress;

            // The resolution of its program ahead of it, when the host prefetches dispatches.
            public ParallelProgramPrefetch.Job? Job;

            // Its packet's indirect-argument window (RenderExecutor.DeferredArguments).
            public RenderExecutor.DeferredArgumentWindow Arguments;
        }

        // What the command thread uses again of the work that has run; null where the sink does not count its items.
        private StreamObjects? _objects;

        public string? TakeStreamObjectReport() => _objects?.TakeReport();

        private sealed record ResolvedDrawWork(ResolvedDraw Record) : DeferredWork;
        // Resolves the programs of deferred draws ahead of them, for a host that answers reads from
        // another thread; draws are deferred whenever it exists.
        private readonly ParallelProgramPrefetch? _parallel;

        // Dispatches get prefetch jobs too, and their gate may leave out the dispatches just before them.
        private readonly bool _prefetchesDispatches;
        private readonly bool _dispatchesCrossDispatches;
        // Draws' jobs too may leave out the dispatches just before them (ParallelProgramPrefetch.SubmitDrawAhead).
        private readonly bool _drawsCrossDispatches;

        // The host resolves draws and dispatches where they run (PendingDraw/PendingDispatch), not on
        // the interpreting thread into resolved records (ResolvedDrawWork/ResolvedDispatchWork).
        private readonly bool _defersWholeWork;

        // The queue state of the work the render thread runs now; _current belongs to the thread
        // interpreting the stream.
        private SubmittedDcbState? _executing;

        private sealed record ResolvedDispatchWork(ResolvedDispatch Record) : DeferredWork
        {
            public override bool IsDispatch => true;
        }

        // With the command stream on its own thread, its draws and dispatches reach the render thread
        // through the sink, which runs or records them with RunDeferred in stream order.
        private IDeferredWorkSink? _sink;

        public IDeferredWorkSink? Sink
        {
            get => _sink;
            set
            {
                _sink = value;
                _objects = value is { CountsItems: true } && _defersWholeWork ? new StreamObjects(value, _parallel) : null;
                _resolvePool?.Dispose();
                _resolvePool = value is not null && _executor is not null && !_defersWholeWork && _pipelines!.SupportsParallelResolution &&
                    _host.RenderHost is { } renderHost && _host.ResolveWorkerCount > 0
                    ? new ResolvePool(this, renderHost, _host.ResolveWorkerCount)
                    : null;
                ReplaceDispatchRuns(value is not null);
                _computeTicketPool?.Dispose();
                _computeTicketPool = value is not null && UsesWorkerDispatchRebinds && _executor is not null && _pipelines is { SupportsParallelResolution: true } pipelines &&
                    ComputeTickets.Mode != ComputeTickets.TicketMode.Off
                    ? new ComputeTickets(pipelines, reads => _host.BeginWorkerResolve(long.MaxValue, reads), () => _host.EndWorkerResolve(),
                        reads => _host.ValidateTicketReads(reads), ComputeTickets.WorkerCount, verify: ComputeTickets.Mode == ComputeTickets.TicketMode.Verify)
                    : null;
                if (_pipelines is not null)
                {
                    _pipelines.Tickets = _computeTicketPool;
                }
            }
        }

        // SHARPEMU_COMPUTE_TICKETS: worker rebinds for direct dispatches, with the command stream on its own thread.
        private ComputeTickets? _computeTicketPool;

        internal ComputeTickets? ComputeTicketPool => _computeTicketPool;

        private bool Producing => Sink is { IsProducerThread: true };

        private sealed class ExecutorSink(CommandStreamTranslation owner) : IResolvedCommandSink
        {
            public long NextSequence() => owner.Producing ? owner.Sink!.NextSequence : 0;

            public bool RecordsAtOnce => !owner.Producing;

            public void Record(ResolvedDraw record)
            {
                owner.LearnDrawWrites(record);
                if (owner._defersWholeWork) owner._storeless.Learn(record, owner._learningBanks);
                owner.CompleteDirect(ref owner._directCandidate, record, owner._executor!);
                if (owner.Producing)
                {
                    owner.Sink!.EnqueueDeferred(new ResolvedDrawWork(record), isDraw: true);
                }
                else
                {
                    owner._sinkRecords++;
                    // Read before Record, which returns the record to its pool. A hull kernel writes the tessellation rings.
                    owner._sinkStores |= record.WritesMemory || record.WritesGuestMemory ||
                        record.WriteStages != Gpu.Abstractions.GpuPipelineStage.None || record.TessellationHull is not null;
                    owner._recorder!.Record(record);
                }
            }

            public void Record(ResolvedDispatch record)
            {
                if (!owner.Producing)
                {
                    owner._sinkRecords++;
                    owner._recorder!.Record(record);
                    return;
                }

                var sink = owner.Sink!;
                if (!record.Skipped && record.IndirectArgumentsAddress == 0 && record.GroupsX != 0 && record.GroupsY != 0 && record.GroupsZ != 0 &&
                    record.Program.KnownWrite is { } known)
                {
                    sink.NoteKnownWrite(known, record.Sequence);
                }
                else if (!record.Skipped && record.DeviceCopy && record.BoundedCopy is { } copy)
                {
                    sink.NoteDeviceCopy(copy.Destination, copy.Source, copy.Words * sizeof(uint), record.Sequence);
                }

                owner._executor!.StartComputePipeline(record);
                var sequence = sink.EnqueueDeferred(new ResolvedDispatchWork(record), isDraw: false);
                if (!record.Skipped)
                {
                    NoteMetadataWrites(sink, record, sequence);
                }
            }

            private static void NoteMetadataWrites(IDeferredWorkSink sink, ResolvedDispatch record, long sequence)
            {
                if (record.ImageClear is { } clear)
                {
                    sink.NoteMetadataWrite(sequence, clear.Descriptor.Address, clear.Size);
                }

                if (record.ConstantFill is { } fill)
                {
                    sink.NoteMetadataWrite(sequence, fill.Address, fill.Size);
                }

                if (record.BoundedFill is { } bounded)
                {
                    sink.NoteMetadataWrite(sequence, bounded.Address, bounded.Size);
                }

                if (record.BoundedCopy is { } copy)
                {
                    sink.NoteMetadataWrite(sequence, copy.Destination, copy.Words * sizeof(uint));
                }

                // The fork's probes (MetadataClearProbe, a span over the record's buffer) carry the byte count as Bytes.
                foreach (var probe in record.MetadataClear)
                {
                    if (probe.Written)
                    {
                        sink.NoteMetadataWrite(sequence, probe.Address, probe.Bytes);
                    }
                }
            }
        }

        public void RunDeferred(DeferredWork work)
        {
            RunDeferredCore(work);
            // The work has run: nothing but the command thread, which may use the object again (StreamObjects), sees it from
            // here on. What it held is let go of now rather than then.
            switch (work)
            {
                case PendingDraw draw:
                    if (StreamObjects.Verifies)
                    {
                        draw.Banks.VerifySnapshot(draw.BanksSerial);
                    }

                    _parallel?.Retire(draw.Job);
                    draw.Job = null;
                    draw.VertexSnapshot = null;
                    draw.IndexSnapshot = null;
                    draw.IndirectOffsets = null;
                    draw.Candidate = null;
                    draw.Arguments = default;
                    break;
                case PendingDispatch dispatch:
                    if (StreamObjects.Verifies)
                    {
                        dispatch.Banks.VerifySnapshot(dispatch.BanksSerial);
                    }

                    _parallel?.Retire(dispatch.Job);
                    dispatch.Job = null;
                    dispatch.Arguments = default;
                    break;
            }
        }

        private void RunDeferredCore(DeferredWork work)
        {
            switch (work)
            {
                case DeferredDraw deferred:
                    JoinDeferredDraw(deferred);
                    return;
                case PendingDraw draw:
                {
                    RepeatVerification? repeatVerification = null;
                    _followsRepeatable = false;
                    _deltaTake = DeltaTake.NotAsked;
                    if (DrawRepeat.Mode != DrawRepeat.RepeatMode.Off && _recorder is not null &&
                        TryRepeatPendingDraw(draw, out repeatVerification))
                    {
                        return;
                    }

                    var recordsBefore = _sinkRecords;
                    _sinkStores = false;
                    var armsBefore = _recorder?.RepeatArms ?? 0;
                    using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DeferredDrawTranslation);
                    var executing = _executing;
                    _executing = draw.State;
                    RecordKnownColorTargets(draw.State, draw.Banks);
                    if (_parallel is not null)
                    {
                        // A job gives its result once: a delta that asked for it leaves the full path the programs it took, or a
                        // resolution of its own.
                        _parallel.Current = _deltaTake == DeltaTake.NotAsked ? draw.Job : null;
                    }

                    var arguments = EnterArgumentWindow(draw.Arguments);
                    OfferPreviousPrograms(draw);
                    if (_deltaTake == DeltaTake.Taken)
                    {
                        _executor!.CarryTakenPrograms(draw.Banks);
                    }

                    _directCandidate = draw.Candidate;
                    try
                    {
                        RunExecutorDraw(draw.SubmitId, draw.State, draw.Banks, draw.Indexed, draw.IndexedArguments, draw.AutoArguments,
                            clearSnapshots: false, draw.IndirectOffsets);
                    }
                    finally
                    {
                        _directCandidate = null;
                        LeaveArgumentWindow(arguments, draw.Arguments);
                        _executing = executing;
                        _executor!.EndProgramCarry();
                        if (_parallel is not null)
                        {
                            _parallel.Current = null;
                        }
                    }

                    if (DrawRepeat.Mode != DrawRepeat.RepeatMode.Off && _recorder is not null)
                    {
                        NoteRepeatedDrawRan(draw, recordsBefore, armsBefore, repeatVerification);
                    }

                    return;
                }
                case PendingDispatch dispatch:
                {
                    using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DeferredDispatchTranslation);
                    var executing = _executing;
                    _executing = dispatch.State;
                    if (_parallel is not null)
                    {
                        _parallel.Current = dispatch.Job;
                    }

                    var arguments = EnterArgumentWindow(dispatch.Arguments);
                    try
                    {
                        ExecuteDispatch(_executor!, dispatch.SubmitId, dispatch.Banks, dispatch.GroupsX, dispatch.GroupsY, dispatch.GroupsZ,
                            dispatch.DispatchInitiator, dispatch.IndirectArgumentsAddress);
                    }
                    finally
                    {
                        LeaveArgumentWindow(arguments, dispatch.Arguments);
                        _executing = executing;
                        if (_parallel is not null)
                        {
                            _parallel.Current = null;
                        }
                    }

                    return;
                }
            }

            if (work is DeferredDispatch deferredDispatch)
            {
                JoinDeferredDispatch(deferredDispatch);
                return;
            }

            if (work is Gpu.Direct.DirectBatch batch)
            {
                RunDirectBatch(batch);
                return;
            }

            RunDeferred(work, _recorder!);
        }

        internal void RunDeferred(DeferredWork work, RenderRecorder recorder)
        {
            switch (work)
            {
                case ResolvedDrawWork draw:
                    recorder.Record(draw.Record);
                    break;
                case ResolvedDispatchWork dispatch:
                    recorder.Record(dispatch.Record);
                    break;
                case DeferredDraw deferred:
                    recorder.Record(deferred.Record!);
                    break;
                case DeferredDispatch dispatch:
                    if (!dispatch.Cancelled)
                    {
                        recorder.Record(dispatch.Record!);
                    }

                    break;
                default:
                    throw _host.Fatal($"The deferred work is unknown: {work.GetType().Name}.");
            }
        }

        // The resolution worker, so the render thread can order it with the stream's other work.
        public ParallelProgramPrefetch? Prefetch => _parallel;

        /// <summary>
        /// Ends the threads this translation started: the pools the sink brought (resolve workers, deferred
        /// dispatch runs, compute tickets) and the program prefetch's resolvers, each with a bounded wait (one still
        /// running then is reported and left). The owner calls it once the stream that fed them has stopped (no
        /// command thread produces into them). Returns whether every one of them ended: only then may the owner
        /// release what they read.
        /// </summary>
        public bool Stop()
        {
            var ended = _resolvePool?.Stop() ?? true;
            ended &= _dispatchRuns?.Stop() ?? true;
            ended &= _computeTicketPool?.Stop() ?? true;
            Sink = null;
            ended &= _parallel?.Stop() ?? true;
            return ended;
        }

        public void Dispose() => _ = Stop();

        // Host work ordered behind the deferred draws before it (a barrier) rather than draining them.
        private sealed record PendingAction(Action Run, ulong WriteAddress, ulong WriteSize) : DeferredWork;

        private readonly Queue<DeferredWork> _pendingDraws = new();

        public bool HasPendingDraws => _pendingDraws.Count != 0;

        // The window the deferred work's packet saw (RenderExecutor.DeferredArguments) while the executor records it; the
        // record it may keep (Keeper) is released once it has been recorded, whatever the outcome.
        private RenderExecutor.DeferredArgumentWindow? EnterArgumentWindow(in RenderExecutor.DeferredArgumentWindow arguments)
        {
            var previous = _executor!.DeferredArguments;
            _executor.DeferredArguments = arguments;
            return previous;
        }

        private void LeaveArgumentWindow(RenderExecutor.DeferredArgumentWindow? previous, in RenderExecutor.DeferredArgumentWindow arguments)
        {
            _executor!.DeferredArguments = previous;
            if (arguments.Keeper is { } keeper) IndirectArgumentWindow.ReleaseKeeper(keeper);
        }

        // Captured on the interpreting thread when a draw or dispatch is deferred: the window of the packet's queue now,
        // and the operand an indirect dispatch's packet fetched. The command thread changes the executor's window at each
        // submission, so the work must not read it where it is recorded.
        private RenderExecutor.DeferredArgumentWindow CaptureArgumentWindow(ulong indirectArgumentsAddress, bool mayKeep)
        {
            if (IndirectArguments is not { } window) return default;
            return new(window, window.Generation, mayKeep ? window.TakeKeeper() : null,
                indirectArgumentsAddress != 0 ? window.DispatchOperand : null);
        }

        // Whether a dispatch or draw the executor recorded behind this thread still has to write these bytes
        // (RenderExecutor.PendingWrites, marked when the record is made and released when it has been recorded).
        public bool HasPendingRecordedWrite(ulong address, ulong size) => _executor?.PendingWrites.HasPending(address, size) == true;

        public int PendingDrawCount => _pendingDraws.Count;

        private bool _draining;

        // A host call made from inside a draining draw runs there and then, not behind the rest.
        public bool IsDraining => _draining;

        // Queues host work that only orders GPU commands to run in issue order with the deferred
        // draws: the draws keep accumulating, so their programs resolve further ahead.
        public void EnqueuePendingAction(Action run, ulong writeAddress = 0, ulong writeSize = 0) =>
            _pendingDraws.Enqueue(new PendingAction(run, writeAddress, writeSize));

        // False only when every deferred draw's programs are resolved and none can store to guest
        // memory, and no queued action (a label) writes these bytes: then nothing queued produces
        // the operand the stream reads there.
        public bool PendingWorkMayWrite(ulong address, ulong size)
        {
            foreach (var work in _pendingDraws)
            {
                if (work is not PendingDraw draw)
                {
                    if (work is PendingAction { WriteSize: not 0 } action &&
                        action.WriteAddress < address + size && address < action.WriteAddress + action.WriteSize)
                    {
                        return true;
                    }

                    continue;
                }

                if (draw.Job is { State: 1, Programs: { } programs })
                {
                    if (RenderExecutor.ProgramsMayWriteMemory(programs))
                    {
                        return true;
                    }
                }
                else if (!_storelessPrograms.Contains(StorelessKey(draw.Banks)))
                {
                    // Not resolved yet: programs at these addresses resolved before without stores.
                    return true;
                }
            }

            return false;
        }

        // The program addresses of draws whose resolved programs stored nothing (render thread only).
        private readonly HashSet<(ulong Export, ulong Legacy, ulong Pixel)> _storelessPrograms = new();

        private static (ulong Export, ulong Legacy, ulong Pixel) StorelessKey(RegisterBanks banks) =>
            (banks.Shader.Vertex.ExportAddress, banks.Shader.Vertex.LegacyVertexAddress, banks.Shader.Pixel.Address);

        private void LearnStoreless(PendingDraw draw)
        {
            if (draw.Job is { State: 1, Programs: { } programs } && !RenderExecutor.ProgramsMayWriteMemory(programs) &&
                _storelessPrograms.Count < 65536)
            {
                _storelessPrograms.Add(StorelessKey(draw.Banks));
            }
        }

        // Runs every deferred draw in issue order with the banks and snapshots it was issued with.
        // A draw calls back into the host, whose entry points drain too: those calls run inside
        // the draw and must not start the next one.
        public void DrainPendingDraws()
        {
            if (_draining)
            {
                return;
            }

            _draining = true;
            try
            {
                DrainPendingDrawsCore();
            }
            finally
            {
                _draining = false;
            }
        }

        private void DrainPendingDrawsCore()
        {
            while (_pendingDraws.TryDequeue(out var work))
            {
                if (work is PendingAction action)
                {
                    action.Run();
                    continue;
                }

                var pending = (PendingDraw)work;
                LearnStoreless(pending);
                var current = _current;
                var state = pending.State;
                _current = state;
                state.CurrentVertexSnapshot = pending.VertexSnapshot;
                state.CurrentIndexSnapshot = pending.IndexSnapshot;
                if (_parallel is not null)
                {
                    _parallel.Current = pending.Job;
                }

                var arguments = EnterArgumentWindow(pending.Arguments);
                try
                {
                    RunExecutorDraw(pending.SubmitId, state, pending.Banks, pending.Indexed, pending.IndexedArguments, pending.AutoArguments,
                        offsets: pending.IndirectOffsets);
                }
                finally
                {
                    LeaveArgumentWindow(arguments, pending.Arguments);
                    _current = current;
                    if (_parallel is not null)
                    {
                        _parallel.Current = null;
                    }
                    ReturnLocalDraw(pending);
                }
            }

            // What follows a drain may change guest memory and cache state the worker reads.
            _parallel?.WaitIdle();
        }

        // A recorder for another recording thread: it neither releases pending writes nor returns the
        // records; ReleaseJoined and RecycleJoined do that once the work is joined in stream order.
        internal RenderRecorder CreateWorkerRecorder(IRenderHost host) =>
            new(host, _pipelines ?? throw _host.Fatal("The translation has no pipelines."), RenderExecutor.DefaultStrictDrawResources, pendingWrites: null, _pool, returnsRecords: false);

        internal static long ReleaseSequence(DeferredWork work) => work switch
        {
            ResolvedDrawWork draw => draw.Record.Sequence,
            ResolvedDispatchWork dispatch => dispatch.Record.Sequence,
            DeferredDraw deferred => deferred.Record!.Sequence,
            DeferredDispatch dispatch => dispatch.Sequence,
            _ => 0,
        };

        internal void ReleaseJoined(long sequence)
        {
            if (sequence != 0) _executor!.PendingWrites.Release(sequence);
        }

        internal void RecycleJoined(DeferredWork work)
        {
            switch (work)
            {
                case ResolvedDrawWork draw:
                    _pool!.Return(draw.Record);
                    break;
                case ResolvedDispatchWork dispatch:
                    _pool!.Return(dispatch.Record);
                    break;
                case DeferredDraw deferred:
                    RecycleDeferredDraw(deferred);
                    break;
                case DeferredDispatch dispatch:
                    RecycleDeferredDispatch(dispatch);
                    break;
            }
        }

        // SHARPEMU_DIAG_SKIP_ALL_DRAWS_AFTER_S=<seconds>: from that many seconds after this process started, every draw
        // is dropped at translation, before its program is resolved or anything is recorded. Dispatches, labels and
        // flips go on. It measures the frame time a draw path of no cost would leave; the picture is wrong by design.
        private static class DrawFloorProbe
        {
            private static readonly long Started = Environment.TickCount64;
            private static readonly long AfterMilliseconds =
                double.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DIAG_SKIP_ALL_DRAWS_AFTER_S"),
                    System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var seconds) && seconds >= 0
                    ? (long)(seconds * 1000)
                    : -1;
            private static int _announced;

            public static bool Active
            {
                get
                {
                    if (AfterMilliseconds < 0 || Environment.TickCount64 - Started < AfterMilliseconds)
                    {
                        return false;
                    }

                    if (Interlocked.Exchange(ref _announced, 1) == 0)
                    {
                        Console.Error.WriteLine("[GPU][DIAG] SHARPEMU_DIAG_SKIP_ALL_DRAWS_AFTER_S: every draw is dropped from now on; the picture is wrong by design.");
                    }

                    return true;
                }
            }
        }

        private bool TryRunExecutorDraw(ulong submitId, SubmittedDcbState state, bool indexed, in DrawIndexedArguments indexedArguments, in DrawAutoArguments autoArguments)
        {
            if (RenderPhaseProfile.Enabled) Diagnostics.DispatchRunTally.NoteDraw();
            if (_executor is null)
            {
                return false;
            }

            var banks = RequireTypedRegisters(state);
            var producing = Producing;
            if (!_defersWholeWork || !producing)
            {
                // A whole draw deferred to the render thread records its targets there (RunDeferred).
                RecordKnownColorTargets(state, banks);
            }

            state.FrameDrawCount++;
            state.SawIndexedDraw |= indexed;
            if (DrawFloorProbe.Active)
            {
                // Diagnostic floor: the draw is dropped before it is resolved or recorded (the picture is wrong).
                state.CurrentIndexSnapshot = null;
                state.CurrentVertexSnapshot = null;
                return true;
            }

            if (TryDirectDraw(submitId, banks, state, indexed, in indexedArguments, in autoArguments, null, out var candidate))
            {
                state.CurrentIndexSnapshot = null;
                state.CurrentVertexSnapshot = null;
                return true;
            }

            if (_defersWholeWork && (_parallel is not null || producing))
            {
                DeferWholeDraw(producing, submitId, state, banks, indexed, in indexedArguments, in autoArguments, offsets: null, candidate);
                return true;
            }

            PendingMark[]? predicted = null;
            HeldWriterTemplates.Template? template = null;
            if (_resolvePool is { } pool && producing && _executor.DrawHasTargets(banks) &&
                (DrawKnownNotToWrite(banks, out var writer) ||
                 writer && indexed && _currentQueueId == 0 && indexedArguments.Opcode == PacketOpcode.DrawIndexOffset2 &&
                 IndirectArguments is not null && indexedArguments.IndexCount != 0 && indexedArguments.InstanceCount != 0 &&
                 indexedArguments.IndirectArgumentsAddress == 0 && state.CurrentIndexSnapshot is null && state.CurrentVertexSnapshot is null &&
                 (predicted = HeldWriters.Predict((banks.Shader.Vertex.ExportAddress, banks.Shader.Pixel.Address),
                     HeldWriterInputs(banks, indexedArguments.StartInstanceUserData, indexedArguments.BaseVertexUserData), banks, out template)) is not null))
            {
                _executor.PrepareDeferredTargetWrites(banks);
                // Preserve any indirect operands before taking the writer's sequence.
                if (predicted is not null)
                    foreach (var mark in predicted) IndirectArguments!.BeforeShaderWrite(mark.Address, mark.Size);
                var deferStarted = DcbParseProfile.Begin();
                DeferDraw(pool, submitId, banks, indexed, in indexedArguments, in autoArguments, predicted: predicted, template: template, candidate: candidate);
                DcbParseProfile.RecordDraw(deferStarted);
                state.CurrentIndexSnapshot = null;
                state.CurrentVertexSnapshot = null;
                return true;
            }

            _directCandidate = candidate;
            RunExecutorDraw(submitId, state, banks, indexed, in indexedArguments, in autoArguments);
            _directCandidate = null;
            return true;
        }

        // A draw (or an indexed draw run) deferred whole to where it runs, with its programs prefetched (_defersWholeWork).
        private void DeferWholeDraw(bool producing, ulong submitId, SubmittedDcbState state, RegisterBanks banks, bool indexed,
            in DrawIndexedArguments indexedArguments, in DrawAutoArguments autoArguments, uint[]? offsets, Gpu.Direct.DirectCandidate? candidate = null)
        {
            var objects = producing ? _objects : null;
            var snapshot = banks.SnapshotFor(objects);
            var gate = producing ? Sink!.Gate : 0;
            var job = producing && ExpectsRepeat(submitId, state, snapshot, indexed, in indexedArguments, offsets, gate)
                ? null
                : _parallel?.SubmitDrawAhead(snapshot, producing && _drawsCrossDispatches ? Sink!.DispatchGate : gate, gate, indexed,
                    indexed ? indexedArguments.StartInstanceUserData : autoArguments.StartInstanceUserData,
                    indexed ? 0 : autoArguments.IndirectArgumentsAddress, objects?.Take(objects.Jobs),
                    producing ? new DrawJobSource(state, submitId) : default);
            var pending = TakePendingDraw(producing, submitId, state, snapshot, indexed, in indexedArguments, in autoArguments, job);
            pending.IndirectOffsets = offsets;
            pending.Candidate = candidate;
            // An indirect draw's packet fetched its record for itself (IndirectArgumentWindow.Executing): the draw's own
            // writes over it keep the operand that packet fetched, as an indirect dispatch's do. One that stores nothing has
            // no such writes: a later packet over the same record need not wait until it is recorded (Fetch, MaySettle).
            pending.Storeless = producing && _storeless.Knows(banks);
            pending.Arguments = CaptureArgumentWindow(0, mayKeep: offsets is null && !pending.Storeless);
            if (producing)
            {
                Sink!.EnqueueDeferred(pending, isDraw: true);
                if (objects is not null)
                {
                    objects.Retire(objects.Draws, pending);
                    if (job is not null)
                    {
                        objects.Retire(objects.Jobs, job);
                    }
                }
            }
            else
            {
                _pendingDraws.Enqueue(pending);
            }

            state.CurrentIndexSnapshot = null;
            state.CurrentVertexSnapshot = null;
        }

        private void RunExecutorDraw(ulong submitId, SubmittedDcbState state, RegisterBanks banks, bool indexed, in DrawIndexedArguments indexedArguments, in DrawAutoArguments autoArguments,
            bool clearSnapshots = true, uint[]? offsets = null)
        {
            var executor = _executor!;
            var drawStarted = DcbParseProfile.Begin();
            _learningKey = (banks.Shader.Vertex.ExportAddress, banks.Shader.Pixel.Address);
            _learningBanks = banks;
            try
            {
                if (indexed && offsets is not null)
                {
                    if (!executor.DrawIndexedRun(submitId, banks, in indexedArguments, offsets))
                    {
                        // The record is the first draw's alone, so the others are drawn one by one, as a resolve-pool host
                        // expands such a run when it records it (JoinDeferredDraw).
                        for (var i = 1; i < offsets.Length; i++)
                        {
                            executor.DrawIndexed(submitId, banks, indexedArguments with
                            {
                                PacketAddress = indexedArguments.PacketAddress + ((uint)i * 20),
                                IndirectArgumentsAddress = indexedArguments.IndirectArgumentsAddress + offsets[i],
                            });
                        }
                    }
                }
                else if (indexed)
                {
                    executor.DrawIndexed(submitId, banks, in indexedArguments);
                }
                else
                {
                    executor.DrawAuto(submitId, banks, in autoArguments);
                }
            }
            finally
            {
                _learningKey = default;
                _learningBanks = null;
                DcbParseProfile.RecordDraw(drawStarted);
                // The snapshot fields belong to the interpreting thread when it is another one.
                if (clearSnapshots)
                {
                    state.CurrentIndexSnapshot = null;
                    state.CurrentVertexSnapshot = null;
                }
            }
        }

        // Keeps the banks the draw was issued under; the flip replays it into the display buffer.
        internal bool TryRetainTargetlessDraw(RegisterBanks banks, in TargetlessDrawArguments arguments)
        {
            if (!_retainsTargetlessDraws)
                return false;
            var state = _executing ?? RequireCurrent();
            if (RenderTrace.Enabled)
            {
                RenderTrace.Write($"TargetlessRetention submit={arguments.SubmitId} replaced={state.RetainedTargetlessDraw is not null} previousSubmit={state.RetainedTargetlessDraw?.Arguments.SubmitId} export=0x{banks.Shader.Vertex.ExportAddress:X16} pixel=0x{banks.Shader.Pixel.Address:X16}");
            }
            state.RetainedTargetlessDraw = new RetainedTargetlessDraw(banks.Clone(), arguments);
            return true;
        }

        public void BeginSubmission(int queueId, ulong submissionId, object? geometrySnapshots, GpuCommandInterpreter interpreter)
        {
            _activeCommandStreamHost = _host;
            var state = GetQueueState(queueId);
            state.AttachInterpreter(interpreter);
            if (_executor is not null) _executor.IndirectArguments = interpreter.IndirectArguments;
            state.ActiveSubmissionId = submissionId;
            var snapshots = geometrySnapshots as SubmittedGeometrySnapshots;
            state.ActiveIndexSnapshots = snapshots?.IndexSnapshots;
            state.ActiveVertexSnapshots = snapshots?.VertexSnapshots;
            _current = state;
            _currentQueueId = queueId;
            _directSubmissions++;
            _host.NoteDirectSubmission();
        }

        private SubmittedDcbState GetQueueState(int queueId)
        {
            if (queueId == 0)
            {
                _gpuState.Graphics.QueueName = "dcb.graphics";
                return _gpuState.Graphics;
            }

            var owner = (uint)(GpuCommandInterpreter.ComputeQueueBase + queueId - 1);
            if (!_gpuState.ComputeQueues.TryGetValue(owner, out var state))
            {
                state = new SubmittedDcbState
                {
                    QueueName = $"acb.compute[{owner}]",
                    CompletionEventId = owner,
                };
                _gpuState.ComputeQueues.Add(owner, state);
            }

            return state;
        }

        private SubmittedDcbState RequireCurrent() =>
            _current ?? throw _host.Fatal("A draw arrived before its submission began.");

        public void DrawIndexed(ulong submitId, in DrawIndexedArguments arguments)
        {
            RecordIndexedDrawState(in arguments);
            if (!TryRunExecutorDraw(submitId, RequireCurrent(), indexed: true, in arguments, default))
                throw _host.Fatal("The command stream has no render executor.");
        }

        internal void RecordIndexedDrawState(in DrawIndexedArguments arguments)
        {
            var state = RequireCurrent();
            state.IndexBufferAddress = arguments.IndexAddress;
            state.IndexBufferCount = arguments.IndexCount;
            state.DrawIndexOffset = 0;
            state.IndexSize = arguments.IndexTypeAndSize & 0x3u;
            state.InstanceCount = Math.Max(arguments.InstanceCount, 1);
            SelectSnapshots(state, arguments.PacketAddress, indexed: true, arguments.IndexAddress, arguments.IndexCount);
        }

        // A host that resolves whole draws where they run (_defersWholeWork: the Metal host) takes the run as one deferred
        // draw carrying its offsets, as TryRunExecutorDraw defers a draw; a host with resolve workers defers it to them.
        public bool TryDrawIndexedRun(ulong submitId, in DrawIndexedArguments first, ReadOnlySpan<uint> offsets)
        {
            var state = RequireCurrent();
            var banks = RequireTypedRegisters(state);
            var producing = Producing;
            var whole = _defersWholeWork && (_parallel is not null || producing);
            var pool = _resolvePool;
            if (TryDirectRun(submitId, banks, state, in first, offsets, out var candidate)) return true;
            if ((!whole && (pool is null || !producing)) || _executor is null ||
                state.ActiveVertexSnapshots is { Count: > 0 } || state.ActiveIndexSnapshots is { Count: > 0 } ||
                !_drawWrites.TryGetValue((banks.Shader.Vertex.ExportAddress, banks.Shader.Pixel.Address), out var known) ||
                !known.Group || known.Registrations != ShaderHeaderRegistry.Registrations ||
                // The whole-draw host checks on this thread without touching the executor's target state; the
                // resolve-pool host also enters the run's targets in the indirect-arguments write interval, as DeferDraw does.
                !(whole
                    ? _executor.CanGroupIndexedConcurrently(banks, in first)
                    : _executor.CanGroupIndexed(banks, in first) &&
                      _executor.PrepareDeferredTargetWrites(banks, first.IndirectArgumentsAddress))) return false;
            if (RenderPhaseProfile.Enabled) Diagnostics.DispatchRunTally.NoteDraw();
            RecordIndexedDrawState(in first);
            var run = offsets.ToArray();
            if (whole)
            {
                if (!producing)
                {
                    // A whole draw deferred to the render thread records its targets there (RunDeferred).
                    RecordKnownColorTargets(state, banks);
                }

                DeferWholeDraw(producing, submitId, state, banks, indexed: true, in first, default, run, candidate);
            }
            else
            {
                RecordKnownColorTargets(state, banks);
                DeferDraw(pool!, submitId, banks, true, in first, default, run, candidate: candidate);
            }

            state.FrameDrawCount += (uint)run.Length;
            state.SawIndexedDraw = true;
            state.CurrentIndexSnapshot = null;
            state.CurrentVertexSnapshot = null;
            return true;
        }

        public void DrawAuto(ulong submitId, in DrawAutoArguments arguments)
        {
            RecordAutoDrawState(in arguments);
            if (!TryRunExecutorDraw(submitId, RequireCurrent(), indexed: false, default, in arguments))
                throw _host.Fatal("The command stream has no render executor.");
        }

        internal void RecordAutoDrawState(in DrawAutoArguments arguments)
        {
            var state = RequireCurrent();
            state.InstanceCount = Math.Max(arguments.InstanceCount, 1);
            SelectSnapshots(state, arguments.PacketAddress, indexed: false, 0, arguments.VertexCount);
        }

        // Candidates are found by packet address; each is validated against the execution-time state.
        private static void SelectSnapshots(SubmittedDcbState state, ulong packetAddress, bool indexed, ulong indexAddress, uint count)
        {
            using var validationScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.GeometrySnapshotValidation);
            var decision = GeometrySnapshotDecision.None;
            state.CurrentVertexSnapshot = null;
            if (state.ActiveVertexSnapshots is not null &&
                state.ActiveVertexSnapshots.TryGetValue(packetAddress, out var vertexSnapshot))
            {
                if (IsCaptureStateCurrent(vertexSnapshot.Capture, state, indexed, indexAddress, count, state.InstanceCount))
                {
                    state.CurrentVertexSnapshot = vertexSnapshot;
                    decision = GeometrySnapshotDecision.Accepted;
                }
                else
                {
                    decision = GeometrySnapshotDecision.Rejected;
                }
            }

            DcbSubmissionProfile.RecordCaptureSelection(decision);
            state.CurrentIndexSnapshot = null;
            if (indexed &&
                state.ActiveIndexSnapshots is not null &&
                state.ActiveIndexSnapshots.TryGetValue(packetAddress, out var indexSnapshot))
            {
                if (indexSnapshot.SourceAddress == indexAddress &&
                    indexSnapshot.IndexCount == count &&
                    IsCaptureStateCurrent(indexSnapshot.Capture, state, indexed, indexAddress, count, state.InstanceCount))
                {
                    state.CurrentIndexSnapshot = indexSnapshot;
                    if (decision != GeometrySnapshotDecision.Rejected)
                    {
                        decision = GeometrySnapshotDecision.Accepted;
                    }
                }
                else
                {
                    decision = GeometrySnapshotDecision.Rejected;
                }
            }

            LastGeometrySnapshotDecisionForTests = decision;
        }


        // These three run where the draws are recorded, behind every deferred one before them. The recorder has the
        // answers: the executor hands its records to a sink here and knows of no pass (RenderExecutor.DirectRecorder), so
        // asking it left every flush without effect. SHARPEMU_FLUSH_ORDERS_STORES=0 (live) does that again.
        public void ReleaseShaderWrites()
        {
            System.Diagnostics.Debug.Assert(!Producing, "Shader writes are released on the thread that records the draws.");
            if (LiveSwitches.FlushOrdersStores.Value != 0)
            {
                _recorder?.ReleaseShaderWrites();
            }
        }

        /// <summary>See <see cref="RenderRecorder.TryHoldRelease"/>; asked where the draws are recorded.</summary>
        public bool TryHoldRelease() => LiveSwitches.FlushOrdersStores.Value != 0 && _recorder?.TryHoldRelease() == true;

        /// <summary>See <see cref="RenderRecorder.HasUnorderedStoresInOpenPass"/>; read where the draws are recorded.</summary>
        public bool HasUnorderedStoresInOpenPass =>
            _recorder is not { } recorder || (LiveSwitches.FlushOrdersStores.Value != 0 && recorder.HasUnorderedStoresInOpenPass);

        /// <summary>See <see cref="RenderRecorder.TakeVertexStoresToOrder"/>; asked where the draws are recorded.</summary>
        public bool TakeVertexStoresToOrder() => _recorder?.TakeVertexStoresToOrder() == true;

        public void Dispatch(ulong submitId, uint endX, uint endY, uint endZ, uint dispatchInitiator, ulong indirectArgumentsAddress = 0)
        {
            var state = RequireCurrent();
            if (_executor is { } executor)
            {
                state.FrameDispatchCount++;
                var banks = RequireTypedRegisters(state);
                var compute = banks.Shader.Compute;
                if (RenderPhaseProfile.Enabled)
                {
                    Diagnostics.DispatchRunTally.NoteDispatch(state, compute.Address, compute.ThreadsX, compute.ThreadsY, compute.ThreadsZ, compute.LocalDataShareSize,
                        compute.UserScalars.ValueSpan((int)Math.Min(compute.UserScalarCount, (uint)UserScalarRegisters.Capacity)), endX, endY, endZ, indirectArgumentsAddress != 0);
                }

                if (_defersWholeWork && Producing)
                {
                    var objects = _objects;
                    var snapshot = banks.SnapshotFor(objects);
                    var sink = Sink!;
                    // A dispatch with no program or no groups resolves nothing (RenderExecutor.Dispatch): no job for it.
                    var job = _prefetchesDispatches && _parallel is { } parallel && compute.Address != 0 &&
                        (indirectArgumentsAddress != 0 || (endX != 0 && endY != 0 && endZ != 0))
                        ? parallel.SubmitCompute(snapshot, _dispatchesCrossDispatches ? sink.DispatchGate : sink.Gate,
                            dispatchInitiator & ~RenderExecutor.DispatchMayOverlapBit, endX, endY, endZ, indirectArgumentsAddress != 0,
                            objects?.Take(objects.Jobs))
                        : null;
                    // The work carries its packet's window: an indirect dispatch whose record the window holds keeps the
                    // operand its packet fetched when its own shader overwrites the record (IndirectArgumentWindow
                    // .BeforeDeferredWrite), recorded in stream order behind the work before it, without waiting here. A
                    // later packet that fetches that record again waits for it (IndirectArgumentWindow.Fetch).
                    var pending = (PendingDispatch?)objects?.Take(objects.Dispatches) ?? new PendingDispatch();
                    pending.SubmitId = submitId;
                    pending.State = state;
                    pending.Banks = snapshot;
                    pending.BanksSerial = snapshot.SnapshotSerial;
                    pending.GroupsX = endX;
                    pending.GroupsY = endY;
                    pending.GroupsZ = endZ;
                    pending.DispatchInitiator = dispatchInitiator;
                    pending.IndirectArgumentsAddress = indirectArgumentsAddress;
                    pending.Job = job;
                    pending.Arguments = CaptureArgumentWindow(indirectArgumentsAddress, mayKeep: indirectArgumentsAddress != 0);
                    sink.EnqueueDeferredDispatch(pending, hasJob: job is not null);
                    if (objects is not null)
                    {
                        objects.Retire(objects.Dispatches, pending);
                        if (job is not null)
                        {
                            objects.Retire(objects.Jobs, job);
                        }
                    }

                    return;
                }
                ExecuteDispatch(executor, submitId, banks, endX, endY, endZ, dispatchInitiator, indirectArgumentsAddress);
                return;
            }

            throw _host.Fatal("The command stream has no render executor.");
        }

        // A dispatch after one suspended on its pipeline, read ahead (ICommandStreamHost.PrefetchDispatchPipeline).
        public void PrefetchDispatchPipeline(RegisterBanks banks, uint endX, uint endY, uint endZ, uint dispatchInitiator) =>
            _executor?.PrefetchDispatchPipeline(banks, endX, endY, endZ, dispatchInitiator);

        private static void ExecuteDispatch(RenderExecutor executor, ulong submitId, RegisterBanks banks, uint endX, uint endY, uint endZ,
            uint dispatchInitiator, ulong indirectArgumentsAddress)
        {
            var executorStarted = DcbParseProfile.Begin();
            try
            {
                executor.Dispatch(submitId, banks, endX, endY, endZ, dispatchInitiator, indirectArgumentsAddress);
            }
            finally
            {
                DcbParseProfile.RecordDispatch(executorStarted);
            }
        }

            // The retained draw runs into the display buffer with the target words it was last bound with.
        private void ReplayRetainedTargetlessDraw(RenderExecutor executor, SubmittedDcbState state, int handle, int displayBufferIndex)
        {
            if (state.RetainedTargetlessDraw is not { } retained)
            {
                return;
            }

            state.RetainedTargetlessDraw = null;
            if (!VideoOutExports.TryGetDisplayBufferInfo(handle, displayBufferIndex, out var displayBuffer) ||
                !state.KnownColorTargets.TryGetValue(displayBuffer.Address, out var words))
            {
                if (RenderTrace.Enabled)
                {
                    RenderTrace.Write($"TargetlessReplay submit={retained.Arguments.SubmitId} outcome=discarded reason=display-buffer-or-target-unavailable handle={handle} index={displayBufferIndex}");
                }
                return;
            }

            var banks = retained.Banks;
            banks.Context.ColorTargets[0] = words;
            banks.Context.RenderTargetMask = 0xF;
            banks.MarkWritten(RegisterStamps.ContextBits);
            var arguments = retained.Arguments;
            if (RenderTrace.Enabled)
            {
                RenderTrace.Write($"TargetlessReplay submit={arguments.SubmitId} outcome=begin destination=0x{displayBuffer.Address:X16}");
            }
            if (arguments.Indexed)
            {
                executor.DrawIndexed(arguments.SubmitId, banks, arguments.Indexed_);
            }
            else
            {
                executor.DrawAuto(arguments.SubmitId, banks, arguments.Auto);
            }

            if (RenderTrace.Enabled)
            {
                RenderTrace.Write($"TargetlessReplay submit={arguments.SubmitId} outcome=executor-returned destination=0x{displayBuffer.Address:X16}");
            }
            TraceAgcShader(
                $"agc.deferred_composite dst=0x{displayBuffer.Address:X16} export=0x{banks.Shader.Vertex.ExportAddress:X16} " +
                $"pixel=0x{banks.Shader.Pixel.Address:X16} size={displayBuffer.Width}x{displayBuffer.Height}");
        }

        public void NoteGuestSync() => _executor?.NoteGuestSync();

        // The interpreter cleared its banks; the translation state drops what it derived from them.
        public void QueueReset(int queueId)
        {
            var state = GetQueueState(queueId);
            state.GuestDrawKind = GuestDrawKind.None;
            state.IndirectArgsAddress = 0;
            state.SawIndexedDraw = false;
            state.IndexBufferAddress = 0;
            state.IndexBufferCount = 0;
            state.IndexSize = 0;
            state.InstanceCount = 1;
            state.DrawIndexOffset = 0;
            TraceAgc($"agc.queue_reset queue={state.QueueName} submission={state.ActiveSubmissionId}");
        }

        // Runs before the display buffer is captured: the deferred composite lands in it first.
        public void PrepareFlip(int handle, int displayBufferIndex)
        {
            var state = _gpuState.Graphics;
            TraceFramePacketSummary(state);
            SyncFlipImages();
            if (_executor is { } executor)
            {
                ReplayRetainedTargetlessDraw(executor, state, handle, displayBufferIndex);
            }
            ResetFlipDrawState(state);
        }

        // The executor can replay a retained draw using the frame's target bindings. In that
        // case the producer must stay parked until replay and capture have run together.
        internal bool TryEndFrameBeforeCapture(int handle, int index)
        {
            var state = _gpuState.Graphics;
            if (_executor is { } executor && state.RetainedTargetlessDraw is not null)
            {
                // Both facts are known on the parser. Neither a missing display index nor an
                // empty frame target table can reach the executor in the replay below.
                if (index >= 0 && state.KnownColorTargets.Count != 0) return false;
                ReplayRetainedTargetlessDraw(executor, state, handle, index);
            }
            TraceFramePacketSummary(state);
            ResetFlipDrawState(state);
            return true;
        }

        internal void SyncFlipImages() => SyncCpuWrittenGuestImages(_context);

        private static void ResetFlipDrawState(SubmittedDcbState state)
        {
            state.SawIndexedDraw = false;
            state.GuestDrawKind = GuestDrawKind.None;
        }
    }

    private static void TraceFramePacketSummary(SubmittedDcbState state)
    {
        if (!_traceFramePackets)
        {
            return;
        }

        var flip = ++state.FlipCount;
        if (flip <= 8 || flip % 60 == 0 || state.FrameDrawCount == 0)
        {
            Console.Error.WriteLine(
                $"[FRAMEPKT] flip={flip} submission={state.ActiveSubmissionId} " +
                $"draws={state.FrameDrawCount} dispatches={state.FrameDispatchCount}");
        }

        state.FrameDrawCount = 0;
        state.FrameDispatchCount = 0;
    }

    // Shared AGC translation host; backends override native draw/dispatch and presentation operations.
    public class TranslatingCommandStreamHost : ManagedCommandStreamHost
    {
        private CommandStreamTranslation? _translation;
        private CommandStreamQueue? _queue;

        public TranslatingCommandStreamHost(ICpuMemory memory)
            : base(memory, new Gpu.Scheduling.EndOfPipeEvents(), VideoOutExports.HeadlessFlipTarget)
        {
        }

        public CommandStreamQueue Queue => _queue ?? throw Fatal("The command stream queue is not attached.");

        // The queue and the host reference each other; the queue is created after the host.
        public void AttachQueue(CommandStreamQueue queue)
        {
            _queue = queue;
            _translation = CreateCommandStreamTranslation(Memory, this);
        }

        protected CommandStreamTranslation Translation => _translation ?? throw Fatal("The command stream translation is not attached.");

        public override void BeginSubmission(int queueId, ulong submissionId, object? geometrySnapshots) =>
            Translation.BeginSubmission(queueId, submissionId, geometrySnapshots, Queue.GetInterpreter(queueId));

        public override void DrawIndexed(ulong submitId, in DrawIndexedArguments arguments) =>
            Translation.DrawIndexed(submitId, in arguments);

        public override void DrawAuto(ulong submitId, in DrawAutoArguments arguments) =>
            Translation.DrawAuto(submitId, in arguments);

        public override void DispatchDirect(ulong submitId, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator, ulong indirectArgumentsAddress = 0) =>
            Translation.Dispatch(submitId, groupsX, groupsY, groupsZ, dispatchInitiator, indirectArgumentsAddress);

        public override void OnQueueReset(int queueId) => Translation.QueueReset(queueId);

        public override ulong PrepareFlip(int handle, int index, int flipMode, long flipArgument)
        {
            Translation.PrepareFlip(handle, index);
            return base.PrepareFlip(handle, index, flipMode, flipArgument);
        }
    }

    // The inline command stream of a backend without a presenter thread (test and startup path).
    internal sealed class HeadlessCommandStream : IGuestCommandStream
    {
        // Command-state tests record packet state; render tests use the executor's recording host.
        private sealed class CommandStateHost(ICpuMemory memory) : TranslatingCommandStreamHost(memory)
        {
            public override void DrawIndexed(ulong submitId, in DrawIndexedArguments arguments) =>
                Translation.RecordIndexedDrawState(in arguments);

            public override void DrawAuto(ulong submitId, in DrawAutoArguments arguments) =>
                Translation.RecordAutoDrawState(in arguments);

            public override void DispatchDirect(ulong submitId, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator, ulong indirectArgumentsAddress = 0)
            {
                Dispatches.Add((submitId, groupsX, groupsY, groupsZ, dispatchInitiator));
            }

            internal List<(ulong Submission, uint GroupsX, uint GroupsY, uint GroupsZ, uint Initiator)> Dispatches { get; } = [];
        }
        private static readonly ConditionalWeakTable<object, HeadlessCommandStream> _streams = new();
        private readonly object _gate = new();

        private HeadlessCommandStream(ICpuMemory memory)
        {
            Host = new CommandStateHost(memory);
            Queue = new CommandStreamQueue(Host);
            Host.AttachQueue(Queue);
        }

        public TranslatingCommandStreamHost Host { get; }

        public CommandStreamQueue Queue { get; }

        public static HeadlessCommandStream For(ICpuMemory memory) =>
            _streams.GetValue(CanonicalMemory(memory), _ => new HeadlessCommandStream(memory));


        // Runs on the submitting thread until nothing runnable is left; blocked heads wait for the next submit.
        public void Submit(uint queue, ulong address, uint dwordCount, ulong submissionId, object? geometrySnapshots)
        {
            lock (_gate)
            {
                if (queue == 0)
                {
                    Queue.EnqueueGraphics(address, dwordCount, submissionId, geometrySnapshots);
                }
                else
                {
                    Queue.EnqueueCompute(queue, address, dwordCount, submissionId, geometrySnapshots);
                }

                RunRunnable();
            }
        }

        public BlockedSnapshot SnapshotBlocked() => Queue.SnapshotBlocked();

        public IdleOutcome Done()
        {
            lock (_gate)
            {
                RunRunnable();
                return Queue.Done();
            }
        }

        private void RunRunnable()
        {
            for (;;)
            {
                switch (Queue.ProcessOne())
                {
                    case SliceResult.Progressed:
                    case SliceResult.Completed:
                        continue;
                    case SliceResult.BlockedWithoutProgress:
                        if (Queue.HasUnblockedPending)
                        {
                            continue;
                        }

                        return;
                    default:
                        return;
                }
            }
        }

        // Retries the blocked heads once; tests use it after they wrote a label.
        public void RetryBlocked()
        {
            lock (_gate)
            {
                Queue.RetryBlocked();
                RunRunnable();
            }
        }
    }

    // Test support: the inline stream of one memory, so a test can retry or inspect blocked heads.
    internal static HeadlessCommandStream GetHeadlessCommandStreamForTests(ICpuMemory memory) =>
        HeadlessCommandStream.For(memory);

    // Test-only view of the index state the last graphics draw translated with.
    internal static bool TryGetGraphicsIndexStateForTests(
        CpuContext ctx,
        out ulong address,
        out uint count,
        out uint offset)
    {
        address = 0;
        count = 0;
        offset = 0;
        if (!_submittedGpuStates.TryGetValue(CanonicalMemory(ctx.Memory), out var gpuState))
        {
            return false;
        }

        address = gpuState.Graphics.IndexBufferAddress;
        count = gpuState.Graphics.IndexBufferCount;
        offset = gpuState.Graphics.DrawIndexOffset;
        return true;
    }

    // Test-only view of the interpreter's index type after the inline stream ran.
    internal static bool TryGetGraphicsIndexSizeForTests(CpuContext ctx, out uint indexSize)
    {
        indexSize = HeadlessCommandStream.For(ctx.Memory).Queue.GetInterpreter(0).IndexTypeAndSize;
        return true;
    }

}
