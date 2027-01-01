// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.GpuCommands;

public enum DrawOffsetSource
{
    Packet,
    IndirectArguments,
}

// Arguments of an indexed draw as the packet stream describes them.
public readonly record struct DrawIndexedArguments(
    ulong PacketAddress,
    uint Opcode,
    uint IndexCount,
    ulong IndexAddress,
    uint IndexTypeAndSize,
    uint InstanceCount,
    int BaseVertex,
    uint FirstInstance,
    DrawOffsetSource OffsetSource,
    // Nonzero when the counts are still in guest memory at this address, laid out as
    // (indexCount, instanceCount, firstIndex, vertexOffset, firstInstance). IndexCount is
    // then the index buffer size and IndexAddress its base.
    ulong IndirectArgumentsAddress = 0,
    // The guest set no index buffer size: IndexCount is only the range seen so far and
    // must not clamp the count read from the arguments.
    bool UnboundedIndexBuffer = false,
    int StartInstanceUserData = -1,
    // The indirect packet named a shader register for the base vertex or the start instance: the
    // value is in that register, and BaseVertex or FirstInstance is 0.
    bool BaseVertexInRegister = false,
    bool FirstInstanceInRegister = false,
    // The vertex program's user data index the indirect packet names for the base vertex, or -1 (StartInstanceUserData
    // likewise): the draw passes BaseVertex and the program stores it there.
    int BaseVertexUserData = -1)
{
    // Predicated, or inside an occlusion query: never left out while its pipeline compiles.
    public bool MustExecute { get; init; }

    // Between a query's begin and end dumps: the samples it passes are read back, whether or not it has a target.
    public bool InOcclusionQuery { get; init; }

    // Retained when CPU argument resolution folds firstIndex into IndexAddress.
    internal uint FirstIndex { get; init; }
}

// Arguments of a non-indexed draw as the packet stream describes them.
public readonly record struct DrawAutoArguments(
    ulong PacketAddress,
    uint Opcode,
    uint VertexCount,
    uint InstanceCount,
    uint FirstVertex,
    uint FirstInstance,
    DrawOffsetSource OffsetSource,
    int StartInstanceUserData = -1,
    // Nonzero when the counts are still in guest memory at this address, laid out as
    // (vertexCount, instanceCount, firstVertex, firstInstance). VertexCount is then a
    // placeholder and the other counts are unused.
    ulong IndirectArgumentsAddress = 0,
    // The indirect packet named a shader register for the start vertex or the start instance: the
    // value is in that register, and FirstVertex or FirstInstance is 0.
    bool FirstVertexInRegister = false,
    bool FirstInstanceInRegister = false,
    int BaseVertexUserData = -1)
{
    // Predicated, or inside an occlusion query: never left out while its pipeline compiles.
    public bool MustExecute { get; init; }

    // Between a query's begin and end dumps: the samples it passes are read back, whether or not it has a target.
    public bool InOcclusionQuery { get; init; }
}

public enum EndOfPipeWriteKind
{
    Write32,
    Write64,
    WriteBack32,
    WriteBack64,
    InterruptOnly,
    Interrupt32,
    Interrupt64,
    InterruptWriteBack32,
    InterruptWriteBack64,
    GdsWrite32,
    ClockWrite,
    ClockWriteBack,
    Flip,
    FlipWithWrite32,
    FlipWithInterruptWriteBack32,

    // RELEASE_MEM data select 7: Value's low 32 bits are added to the dword at Destination
    // once the work before it has finished.
    AtomicAdd32,
}

// A completion the host records on the current command buffer. The label itself is
// already in guest memory unless the host explicitly defers end-of-pipe labels.
// ReferenceClock marks a payload that is the GPU reference clock sampled as the packet was
// parsed (an end-of-pipe timestamp or a COPY_DATA of the clock, whatever its kind), so a
// host that publishes the label later may sample the clock again when the work finished.
public readonly record struct EndOfPipeWrite(
    EndOfPipeWriteKind Kind,
    ulong SubmitId,
    ulong Destination = 0,
    ulong Value = 0,
    int EventId = 0,
    uint ContextId = 0,
    uint GdsWordOffset = 0,
    uint GdsWordCount = 0,
    int FlipHandle = 0,
    int FlipIndex = 0,
    int FlipMode = 0,
    long FlipArgument = 0,
    ulong FlipRequestId = 0,
    bool ReferenceClock = false,
    bool WaitForGpu = false,
    // SHARPEMU_END_OF_PIPE_SOFT_WAITS: the host names the GPU tick that completes this write.
    EndOfPipeLanding? Landing = null);

// The host state a command block (or a refusal to give one) was read under: four counters the
// host bumps whenever bytes a packet read could return, or whether that read would wait, change.
public readonly record struct CommandReadToken(long First, long Second, long Third, long Fourth);

// Everything a packet handler needs from the renderer, the caches, the scheduler and video out.
public interface ICommandStreamHost
{
    ICpuMemory Memory { get; }

    // The indirect-argument window (IndirectArgumentWindow): a host that returns a tracker keeps the operand an indirect
    // packet fetched when its own shader overwrites the record. Public so an extracted backend can take part.
    IndirectArgumentWrites? IndirectArgumentWrites => null;
    // The record's bytes as the CPU holds them, without waiting for GPU work; false when the host cannot tell.
    bool TryReadIndirectBacking(ulong address, Span<byte> bytes) => false;
    // A host that records whole draws and dispatches behind the interpreter (on another thread, or later on this one)
    // runs all of that work before returning, and says whether there was any. The window asks before it answers a
    // packet that fetches a record it already holds again: the work queued since may keep that record's operand or end
    // it, as the same work recorded in stream order would have before the packet was reached.
    bool SettleDeferredWork() => false;

    // Whether this host evaluates direct draws (TryEvaluateDirect). Without it the command thread neither identifies draws
    // nor learns their states, which would cost every draw a digest for nothing.
    internal bool EvaluatesDirectDraws => false;

    internal unsafe bool TryEvaluateDirect(Direct.DirectTable table, ReadOnlySpan<uint> userData, ulong shaderBase, uint* output, ulong* registers) => false;

    internal long DirectOrder => 0;

    internal void NoteDirectSubmission()
    {
    }

    internal void RunBetweenDirectDraws()
    {
    }

    internal int RecordDirect(Direct.DirectBatch batch, int index, int end, RenderRecorder recorder) => 0;

    internal bool RecordsDirectStrands => false;

    internal void DispatchDirectStrand(Direct.DirectStrand strand)
    {
    }

    internal bool ReleaseDirectStrands(Direct.DirectBatch batch) => true;

    internal void BeginDirectCapture(Direct.DirectVariant variant)
    {
    }

    internal void EndDirectCapture()
    {
    }

    IRenderHost? RenderHost => this as IRenderHost;

    bool TryRecordLodStatistics(ulong destination, uint size) => false;

    /// <summary>
    /// GET_LOD_STATS measured on the GPU: the host writes the counter bank into the guest
    /// buffer after the work recorded before the packet, and clears the bank when
    /// <paramref name="resetCounters"/> is set. False leaves the packet to the interpreter's
    /// bound-slot fallback.
    /// </summary>
    bool TryRecordLodStatistics(ulong destination, uint size, bool resetCounters) =>
        TryRecordLodStatistics(destination, size);

    // The same on the queue that recorded the packet (the Vulkan presenter records the report on that queue's stream).
    bool TryRecordLodStatistics(int queueId, ulong destination, uint size) => TryRecordLodStatistics(destination, size);

    // The interpreter's call. The Metal host implements the reset form; a host that records per queue implements this.
    bool TryRecordLodStatistics(int queueId, ulong destination, uint size, bool resetCounters) =>
        TryRecordLodStatistics(destination, size, resetCounters);

    // Reads guest memory the GPU may have written; the host synchronizes GPU-owned pages first.
    bool TryReadGuest(ulong address, Span<byte> destination);

    /// <summary>
    /// Whether this host fills <see cref="TryReadCommandBlock"/> blocks. A host that does not
    /// is read one packet at a time, as before.
    /// </summary>
    bool SupportsCommandBlocks => false;

    /// <summary>
    /// Reads <paramref name="block"/>.Length bytes of command memory in one go, for a stream
    /// that serves its next packets from the copy. True only when every byte is what
    /// <see cref="TryReadGuest"/> would return for it right now without waiting for the GPU
    /// and without any pending command-processor bytes over it; otherwise false, and the
    /// stream reads that region one packet at a time. <paramref name="token"/> names the
    /// host state the answer (granted or refused) rests on, and is set either way.
    /// </summary>
    bool TryReadCommandBlock(ulong address, Span<byte> block, out CommandReadToken token)
    {
        token = default;
        return false;
    }

    /// <summary>
    /// Whether nothing the host tracks has changed since <paramref name="token"/> was taken, so
    /// a block read then, or a refusal given then, still holds.
    /// </summary>
    bool IsCommandBlockCurrent(in CommandReadToken token) => false;

    // Reads a packet operand (a label, a predicate, indirect arguments): memory earlier work may
    // write, unlike the packets themselves. A host that defers work completes it first.
    bool TryReadGuestOperand(ulong address, Span<byte> destination) => TryReadGuest(address, destination);

    /// <summary>
    /// Before the stream reads, changes and stores a guest word itself (an atomic or semaphore packet): returns once every
    /// earlier write of the stream to these bytes is in guest memory and none can land over the store that follows. It may
    /// wait, so the caller holds no <see cref="Packets.GuestAtomicGate"/>: a completion takes it to land an atomic add.
    /// </summary>
    void SettleGuestBytes(ulong address, ulong size)
    {
    }

    /// <summary>
    /// Reads bytes <see cref="SettleGuestBytes"/> settled, under the word's gate. A host whose settle does nothing has no
    /// store that needs the gate to land, and reads them as any operand.
    /// </summary>
    bool TryReadSettledGuest(ulong address, Span<byte> destination) => TryReadGuestOperand(address, destination);

    // What the host knows about a guest range a read of the stream could not read (mapped, unmapped since, private),
    // for the fatal that ends the stream. Diagnostics only.
    string DescribeGuestRead(ulong address, ulong size) => string.Empty;
    // A read of a command buffer whose packets the stream reads next, through TryReadGuestOperand or TryReadGuest:
    // spanBytes from the address on are that buffer. A host that must wait for earlier work before this read also
    // brings in the whole span then, so the reads of the packets that follow need no wait of their own. The bytes
    // read are the same.
    bool TryReadCommandSpan(ulong address, Span<byte> destination, ulong spanBytes, bool operand) =>
        operand ? TryReadGuestOperand(address, destination) : TryReadGuest(address, destination);

    // TryReadCommandSpan for a called buffer of bufferBytes, which earlier work may have built (GpuCommandInterpreter.
    // ReadBehindEarlierWork): that work comes first. A host that can tell which of the work it holds may have stored into the
    // buffer need not run the rest first.
    bool TryReadCalledCommands(ulong address, Span<byte> destination, ulong spanBytes, ulong bufferBytes) =>
        TryReadCommandSpan(address, destination, spanBytes, operand: true);

    // Reads the label a wait polls. A stale value only suspends the wait until a retry, so a host
    // that runs work behind the stream need not complete it first.
    bool TryReadGuestWaitOperand(ulong address, Span<byte> destination) => TryReadGuestOperand(address, destination);
    // The first look at a wait: a host that keeps a relaxed copy may answer from it and say so
    // (stale), and the interpreter reads again with allowStale off when the copy does not satisfy
    // the compare. A host without one takes it as the first look that commits nothing.
    bool TryReadGuestWaitOperand(ulong address, Span<byte> destination, bool allowStale, out bool stale)
    {
        stale = false;
        return TryReadGuestWaitOperand(address, destination, commitPendingWrite: false);
    }

    // Draws resolve ahead of the stream on this many worker threads; zero resolves them on the stream thread.
    int ResolveWorkerCount => 0;

    // Accept the complete run or leave every packet for the normal draw handler.
    bool TryDrawIndexedRun(ulong submitId, in DrawIndexedArguments first, ReadOnlySpan<uint> offsets) => false;

    // The render host rewrites the vertex order of last-provoking-vertex and polygon-mode draws on the CPU
    // (IRenderHost.RewritesVertexOrderOnCpu): such draws need their counts, so they never form an indexed draw run.
    bool RewritesVertexOrderOnCpu => false;

    // Reads on this thread now serve a draw at this stream position: a range earlier work may still
    // write refuses with SerialResolveRequiredException, every other read lands in the log.
    void BeginWorkerResolve(long sequence, ResolveReadLog reads)
    {
    }

    void EndWorkerResolve()
    {
    }

    // At the stream position of the draw: whether the bytes a worker read are what it would read now.
    bool ValidateWorkerReads(ResolveReadLog reads) => true;

    bool ValidateWorkerReads(ResolveReadLog reads, long sequence) => ValidateWorkerReads(reads);

    /// <summary>
    /// Reads the label a wait packet polls, as memory holds it now.
    /// </summary>
    /// <remarks>
    /// The hardware's command processor reads memory and stalls on the value it finds, so a
    /// poll must not wait for work that is about to write those bytes: an unmet compare
    /// suspends the submission and the host wakes it when the write lands, so a stale value
    /// only delays the wait until a retry. A host that puts the write in a command buffer has
    /// to make sure that buffer is on its way, or nothing will ever change the bytes - when
    /// <paramref name="commitPendingWrite"/> is set: the first look at a wait commits nothing,
    /// because the queue's own store or a recorded label may satisfy it without the bytes
    /// changing. Hosts whose operand reads do not wait need no override.
    /// </remarks>
    bool TryReadGuestWaitOperand(ulong address, Span<byte> destination, bool commitPendingWrite) =>
        TryReadGuestWaitOperand(address, destination);

    /// <summary>
    /// Whether recorded work still owes these bytes and will land them on its own, so that
    /// a packet reading them (a predicate, a COND_EXEC flag, a COND_WRITE compare, a branch)
    /// should suspend on them instead of stalling the worker until the GPU has finished.
    /// </summary>
    /// <remarks>
    /// A host that answers true has already made sure the owing work is on its way (it
    /// committed the buffer that carries it) and will wake guest-memory waits when it
    /// completes. False means the bytes can be read now: they are final, or only the
    /// host's ordinary operand read can produce them (an image writeback), which then waits.
    /// </remarks>
    bool CommitPendingOperandWrite(ulong address, ulong size) => false;

    /// <summary>
    /// Whether recorded GPU work still owes these bytes, in which case the caller takes them as zero
    /// without waiting and the host checks them (<see cref="ConditionalExecuteSpeculation.Verify"/>)
    /// once that work completes. False means they are not owed that way and are read as usual.
    /// </summary>
    bool TryTakeOwedOperandAsZero(ulong address, ulong size) => false;

    /// <summary>
    /// Whether an end-of-pipe GDS store (<see cref="EndOfPipeWriteKind.GdsWrite32"/>) is
    /// copied out of the data share by this host in stream order, after the work before it.
    /// Otherwise the interpreter synchronizes with the GPU and writes the words itself.
    /// </summary>
    bool WritesGdsAtEndOfPipe => false;

    // Immediate hosts retain their ordinary memory effects. An ordered host
    // must finish this owned operation before interpreter results are consumed.
    bool TryWriteGuest(ulong address, ReadOnlySpan<byte> source, string kind = "WRITE_BYTES") => Memory.TryWrite(address, source);
    void ExecuteGuestMemoryOperation(Action operation, string kind = "MEMORY_OPERATION", ulong address = 0, ulong bytes = 0, ulong value = 0) => operation();
    void ExecuteCommandMemoryOperation(CommandMemoryOperation operation) =>
        ExecuteGuestMemoryOperation(() => operation.Execute(this), operation.DebugName,
            operation.Address, operation.ByteCount, operation.Value);

    // As BeginWorkerResolve, but a read the worker cannot serve and log refuses the resolve (SerialResolveRequiredException):
    // a deferred dispatch member rolls back to the command thread instead.
    void BeginStrictWorkerResolve(long sequence, ResolveReadLog reads) => BeginWorkerResolve(sequence, reads);

    // The deferred dispatch runs of the stream thread, or null.
    IDeferredDispatchRuns? DispatchRuns => null;

    // SHARPEMU_COMPUTE_TICKETS: the worker rebinds direct dispatches take ahead of the stream, or null.
    SharpEmu.Libs.Gpu.Pipelines.ComputeTickets? ComputeTickets => null;

    // At a compute ticket's take: whether the bytes its worker read are what the stream would read now. The ticket was
    // requested ahead of earlier dispatches, so writes they posted since must refuse it.
    bool ValidateTicketReads(ResolveReadLog reads) => ValidateWorkerReads(reads);

    // Runs commands other threads posted to this worker. Called before every packet.
    void RunPendingCommands();

    PendingCommandSignal CommandSignal => PendingCommandSignal.AlwaysRaised;

    // Starts a slice of a submission; the geometry snapshots were captured when it was submitted.
    void BeginSubmission(int queueId, ulong submissionId, object? geometrySnapshots);

    // The stream passed a point the guest CPU orders its stores against without a new submission: a wait met by a
    // label in guest memory, or a rewind whose valid bit is set. Commands after it must see the CPU's earlier stores, so
    // a host that captures guest memory once per stretch of the stream starts a new stretch here.
    void NoteGuestOrderPoint()
    {
    }

    // The stream passed a wait (on memory, a semaphore, an atomic compare, a rewind, a flip or a display buffer), signaled
    // a semaphore, applied an atomic operation or released a completion (a label, an interrupt, a flip): the guest may
    // rely on the order of the dispatches on either side of it, so the host orders them as the rule before did.
    void NoteGuestSync()
    {
    }

    void Flush();

    void FlushSlice() => Flush();

    // The slice BeginSubmission started has ended (after its FlushSlice, its completion and its garbage collection).
    void EndSlice()
    {
    }

    // The slice that just ended was the submission's last: the stream reads nothing of it any more.
    void EndSubmission(int queueId, ulong submissionId)
    {
    }

    // The running submission calls or chains to this buffer. Before the first of its packets is read.
    void NoteCalledCommands(ulong address, uint dwordCount)
    {
    }

    // A frame boundary: submits what the frame recorded. The submitter resumes once it returns, so a
    // host that runs the stream ahead of its recording returns only after the frame is recorded.
    void FlushFrame() => Flush();

    // A run-ahead host may acknowledge this boundary from the renderer after an earlier flip
    // capture. The queue can parse on while Done still enforces its configured frame lead.
    bool TryDeferFrameBoundary(Action acknowledge) => false;

    void WaitForPendingFlipCapture() { }

    void FlushAndWait();

    void SynchronizeGpu();

    void RunGarbageCollector();

    void EmitGlobalBarrier();

    // An acquire, release or cache event orders earlier shader stores before later work: with barrier, the global
    // barrier; with release, ReleaseShaderWrites after it. One call, so a host that queues host work for another thread
    // queues one item for both (and may leave out a repeat with nothing queued since).
    void OrderShaderWrites(bool barrier, bool release)
    {
        if (barrier)
        {
            EmitGlobalBarrier();
        }

        if (release)
        {
            ReleaseShaderWrites();
        }
    }

    // The guest waited for or invalidated earlier shader stores (a pixel-shader partial flush,
    // a cache flush, an acquire), so a consumer of them can follow. A host whose executor keeps
    // the render pass open after a fragment-stage store ends that pass here.
    void ReleaseShaderWrites() { }

    void FillBuffer(ulong address, ulong size, uint value, bool isGds);

    void CopyBuffer(ulong destination, ulong source, ulong size, bool destinationIsGds, bool sourceIsGds);

    // Records a direct packet write for the image-clear trace; see docs/image-clear-tracing.md.
    void TraceGuestWrite(string operation, ulong address, ulong size) { }

    // Prints recorded writers of a range for the image-clear trace.
    void TraceWritersOf(string subject, ulong address, ulong size) { }

    void ReadGds(Span<uint> destination, uint wordOffset, uint wordCount);

    // A deferred host owns the scalar label payload and must publish its bytes
    // successfully after preceding GPU work, before any interrupt/flip acknowledgement.
    // Other hosts retain the existing immediate interpreter label writes.
    bool DefersEndOfPipeLabels => false;

    /// <summary>Whether this host publishes one kind of label itself, after its work.</summary>
    /// <remarks>
    /// Kinds differ in what the guest does with them. A fence the guest polls before reusing
    /// the memory the work reads has to be published after that work or the reuse races it;
    /// a timestamp is read for its value and not as permission to touch anything.
    /// </remarks>
    bool DefersEndOfPipeLabel(EndOfPipeWriteKind kind) => DefersEndOfPipeLabels;

    // SHARPEMU_END_OF_PIPE_SOFT_WAITS on a host that defers labels: a label this host defers still releases another
    // queue's wait at parse time through the queue's pending labels, as an immediately written one does, so it takes a
    // landing too. Only a host that names the tick of every landing it is handed (EndOfPipeLanding.Recorded) and reports
    // that tick's completion (CommandStreamQueue.NotifyCompletedGpuTick) answers true; any other host's deferred labels
    // take no landing, as before.
    bool RecordsDeferredLabelLandings => false;

    // A host that counts no occlusion samples (Metal). Its ZPASS_DUMP pairs are the
    // always-visible ones: every dump writes one value from a counter that only grows to
    // 16 depth blocks, and the counter select and reset events are ignored, so an end dump
    // always reads later than its begin, whichever queue, select or reset came between.
    bool PublishesSyntheticOcclusionDumps => false;

    // Return completed samples for counter zero. False keeps the legacy fallback.
    bool TryReadOcclusionCounter(int queueId, out ulong value)
    {
        value = 0;
        return false;
    }

    bool ResetOcclusionCounter(int queueId) => false;

    bool DumpOcclusionCounter(int queueId, ulong address, uint instanceMask, uint strideBytes) => false;

    bool HasPendingPublications(int queueId) => false;

    bool HasGpuWrittenCommandData(ulong address, ulong size) => true;

    // The indirect-argument window's question (IndirectArgumentWindow.Fetch, PreserveReads): may GPU work still write
    // this record? Separate from HasGpuWrittenCommandData, which also decides whether a register or ticket table captured
    // at submit may be used: a host that answers the window exactly but cannot answer for tables (work it holds
    // unrecorded, GPU stores that already landed) keeps re-reading tables.
    bool HasGpuWrittenIndirectArguments(ulong address, ulong size) => HasGpuWrittenCommandData(address, size);

    bool HasPendingMemoryPublication(ulong address, ulong size) => false;

    // After a wait on another queue's unpublished label, this queue's writes must not land first.
    // True when the write was held back; the host publishes it after that label.
    bool TryDeferOrderedWrite(int queueId, ulong address, ReadOnlySpan<byte> source) => false;

    // True when a read-modify-write must wait for the same reason; the caller suspends and retries.
    bool MustHoldForCrossQueueOrder(int queueId) => false;

    // Returns false when a pending publication hides the bytes from the command processor.
    bool TryReadDeferredLabel(int queueId, ulong address, ulong size, out bool deferred, out ulong value)
    {
        deferred = false;
        value = 0;
        return true;
    }

    bool TryDeferEndOfPipe(int queueId, in EndOfPipeWrite write) => false;

    void RecordEndOfPipe(in EndOfPipeWrite write);

    /// <summary>
    /// The GPU tick a label deferred now will have landed by, or zero when this host does
    /// not record such labels in GPU order. Other queues' waits may treat a recorded label
    /// as written until that tick completes: every queue encodes into one GPU stream in
    /// order, so their later work runs after the label all the same, while the guest CPU
    /// still sees the bytes only when the GPU writes them.
    /// </summary>
    ulong PendingLabelTick => 0;

    /// <summary>
    /// Whether the command-processor memory writes (WRITE_DATA, DMA_DATA fills and copies,
    /// the graphics queue's COPY_DATA immediates) are handed to this host to land in record
    /// order with its deferred end-of-pipe labels, instead of being written as parsed.
    /// </summary>
    /// <remarks>
    /// A host that defers labels runs the parser far ahead of the GPU. A write made at parse
    /// time then reaches the guest before labels recorded ahead of it, which on the hardware
    /// it never does once a wait between them has stalled the command processor; a guest
    /// that recycles memory on such a write (Demon's Souls) has the late label land in it.
    /// </remarks>
    bool DefersCommandProcessorWrites => false;

    /// <summary>Writes command-processor bytes in record order with deferred labels.</summary>
    void RecordCommandProcessorWrite(ulong address, ReadOnlySpan<byte> source, string kind)
    {
        if (!TryWriteGuest(address, source, kind))
        {
            throw Fatal($"The command stream cannot write guest memory: address=0x{address:X16} size={source.Length}.");
        }
    }

    /// <summary>
    /// <see cref="RecordCommandProcessorWrite(ulong, ReadOnlySpan{byte}, string)"/> from a queue that knows whether the
    /// write is causal: since that queue's previous one it read a value not yet landed, or flushed, wrote back or
    /// acquired. Only a causal write says the work before it is done, so only it has to reach the guest no sooner than
    /// the labels before it; a host that cannot tell them apart treats every write as causal.
    /// </summary>
    void RecordCommandProcessorWrite(ulong address, ReadOnlySpan<byte> source, string kind, bool causal) =>
        RecordCommandProcessorWrite(address, source, kind);

    /// <summary><see cref="RecordCommandProcessorQwords(ulong, int, ulong, ulong, string)"/> with the causal flag.</summary>
    void RecordCommandProcessorQwords(ulong address, int count, ulong strideBytes, ulong value, string kind, bool causal) =>
        RecordCommandProcessorQwords(address, count, strideBytes, value, kind);

    /// <summary>
    /// Writes <paramref name="count"/> copies of one eight-byte value, <paramref name="strideBytes"/>
    /// apart, in record order with deferred labels: the same bytes, in the same order, as
    /// <paramref name="count"/> calls to <see cref="RecordCommandProcessorWrite"/> with nothing between
    /// them. A host that can record them as one write does; the default does exactly that.
    /// </summary>
    void RecordCommandProcessorQwords(ulong address, int count, ulong strideBytes, ulong value, string kind)
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        for (var index = 0; index < count; index++)
        {
            RecordCommandProcessorWrite(address + (ulong)index * strideBytes, bytes, kind);
        }
    }

    /// <summary>A DMA fill of guest memory that lands in record order with deferred labels.</summary>
    void FillBufferInOrder(ulong address, ulong size, uint value) => FillBuffer(address, size, value, isGds: false);

    /// <summary>A DMA copy between guest ranges that lands in record order with deferred labels.</summary>
    void CopyBufferInOrder(ulong destination, ulong source, ulong size) =>
        CopyBuffer(destination, source, size, destinationIsGds: false, sourceIsGds: false);

    // Delivers the interrupt now, without waiting for the GPU.
    void TriggerInterrupt(int eventId, uint contextId);

    bool HasFlipSlot();

    // Capture and choose the publication path at the flip's stream position. For a label,
    // the returned predicate says whether it took the ordinary immediate-store path.
    bool TryPostPublicationFlip(int queueId, in EndOfPipeWrite write, out Func<bool>? immediateLabel)
    {
        immediateLabel = null;
        return false;
    }

    // Reserves and prepares a flip; the request id is never zero.
    ulong PrepareFlip(int handle, int index, int flipMode, long flipArgument);
    ulong PrepareFlip(int queueId, int handle, int index, int flipMode, long flipArgument) =>
        PrepareFlip(handle, index, flipMode, flipArgument);

    // True when no request still targets the buffer, so the stream may render into it.
    bool IsFlipDone(int handle, int index);

    // A video-out export flip reached its place in the graphics queue: capture the buffer now.
    void PrepareRecordedGpuFlip(int queueId, int handle, int index, ulong requestId, int mode, long argument) =>
        PrepareCpuFlip(handle, index, requestId);
    void PrepareCpuFlip(int handle, int index, ulong requestId);

    void DrawIndexed(ulong submitId, in DrawIndexedArguments arguments);

    void DrawAuto(ulong submitId, in DrawAutoArguments arguments);

    void DispatchDirect(ulong submitId, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator, ulong indirectArgumentsAddress = 0);

    // True when the draw or dispatch just handed over could not run because its
    // pipeline is still compiling. The packet then suspends and runs again when the
    // backend reports the pipeline ready; nothing is skipped.
    bool ConsumePipelineNotReady() => false;

    // True when the host wants the dispatches after one that suspended on its pipeline read
    // ahead (GpuCommandInterpreter.PrefetchPipelinesAhead), so their compiles start beside it.
    bool PrefetchesPipelines => false;

    // One dispatch the packets after a suspended one make, with the shader registers it will
    // run with on a scratch copy: the host may start compiling its pipeline. Nothing is recorded
    // and nothing may be consumed; the dispatch itself still runs when the stream reaches it.
    void PrefetchDispatchPipeline(RegisterBanks banks, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
    }

    // A PSSR (Pro mode super resolution) dispatch: upscale the packet's colour into its output image at this point in
    // the stream. The Vulkan presenter and the Metal render host run it; a host that does not leaves the game's
    // upscaled target unwritten, so the first one is reported.
    void DispatchSuperResolution(Upscaling.SuperResolutionDispatch dispatch)
    {
        if (Interlocked.Exchange(ref _superResolutionRefused, 1) == 0)
        {
            Console.Error.WriteLine($"[GPU][WARN] A PSSR super-resolution dispatch was not run: {GetType().Name} has no upscaler.");
        }
    }

    private static int _superResolutionRefused;

    // True when an indirect dispatch in workgroup units reads its group counts on the
    // GPU, so the interpreter need not wait for the GPU to read them back first.
    bool ResolvesIndirectDispatchOnGpu => false;

    // The same for an indirect dispatch in thread units, whose conversion to groups the host
    // then also does on the GPU (IRenderHost.TryDispatchThreadsIndirect). The Metal host's form.
    bool ResolvesThreadIndirectDispatchOnGpu => false;

    // True when an indirect dispatch whose arguments count threads (DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS) also keeps
    // its counts on the GPU (IRenderHost.PrepareThreadDispatch). The Vulkan host's form of the same thing.
    bool ResolvesIndirectThreadDispatchOnGpu => false;

    // True when an indexed indirect draw may be handed over with its arguments still in
    // guest memory (DrawIndexedArguments.IndirectArgumentsAddress).
    bool ResolvesIndirectDrawOnGpu => false;

    // The same for a non-indexed indirect draw (DrawAutoArguments.IndirectArgumentsAddress).
    // Such a draw is handed over that way only while HasPendingGpuWrite says reading its
    // arguments would wait; final arguments are read at once.
    bool ResolvesIndirectAutoDrawOnGpu => false;

    // True when GPU work already recorded may still write these guest bytes, so that a CPU
    // read of them now would wait for it.
    bool HasPendingGpuWrite(ulong address, ulong size) => true;

    // Called before the CPU reads an indirect draw's arguments; a host may count it.
    void NoteIndirectArgumentsReadOnCpu(ulong address, ulong size) { }

    // Called when a queue reset packet clears the processor.
    void OnQueueReset(int queueId);

    Exception Fatal(string message);
}
