// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.HLE.DsTrace;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Gpu.GpuCommands;

// The packet a handler executes: header fields plus its position in the cursor.
public readonly record struct PacketContext(uint Header, ulong PacketAddress, uint Offset, uint Remaining, uint Total)
{
    public uint Length => PacketHeader.Length(Header);

    public uint Opcode => PacketHeader.Opcode(Header);

    public uint CustomCode => PacketHeader.CustomCode(Header);
}

public readonly record struct FlipRequest(int Handle, int Index, int FlipMode, long FlipArgument);

// Parses one queue's command stream and keeps that queue's register and packet state.
public sealed partial class GpuCommandInterpreter : SharpEmu.HLE.GuestMemory.IGuestReadPacketSource
{
    public const int ComputeQueueBase = 0x20;
    public const uint ConstantRamDwords = 0x3000;
    public const uint RingChunkBytes = 0x10000;

    // SHARPEMU_GPU_STRICT_HEADERS: fail at the first header that is not a type-3 packet.
    internal bool StrictHeaders { get; set; } = GpuStreamDiagnostics.StrictHeaders;

    private readonly ICommandStreamHost _host;
    private readonly RegisterBanks.CommandStampBatch _commandStamps = new();
    private PacketHandler?[] _packetHandlers = PacketDispatchTable.Opcodes;
    private readonly List<uint[]> _payloadScratchByDepth = new();
    private readonly List<PacketWindow> _packetWindowsByDepth = new();
    private long _packetWindowGeneration;
    private PendingCommandSignal _pendingCommands = PendingCommandSignal.AlwaysRaised;
    private readonly uint[] _constantRam = new uint[ConstantRamDwords];
    private PacketCursorStack? _execution;
    private bool _chainRequested;
    private ulong _packetSerial;

    // DSTRACE SLICE: packets run so far, read by the queue around a slice.
    internal ulong DsPacketSerial => _packetSerial;

    // The packet the interpreter last read and how deep in indirect buffers (SHARPEMU_TRACE_BOUNDARY_WAITS).
    internal ulong LastPacketAddress;
    internal int LastPacketDepth;
    internal (uint Header, uint W1, uint W2, uint W3) LastPacketWords;
    private ReadOnlyMemory<byte> _submittedCommands;
    private IReadOnlyDictionary<ulong, byte[]>? _submittedRegisterTables;

    // The copy holds the root's packet words only (the split's): register tables are read from memory, and the rule
    // that a GPU-written table wins over a captured one has nothing to decide.
    private bool _submittedTablesFromCopy;
    private ulong _submittedCommandAddress;
    private ulong _lastWriteAddress;
    private ulong _lastWriteValue;
    private int _lastWriteLength;
    private ulong _lastWritePacket;
    private Func<bool>? _lastWriteIsImmediate;
    // SHARPEMU_END_OF_PIPE_SOFT_WAITS: the packet whose passed wait waits softly for a release, whether the last slice
    // stopped for it, and the address of the packet whose handler runs now.
    private SoftWait? _softWait;
    private bool _suspendedForLanding;
    private ulong _packetAddress;

    void SharpEmu.HLE.GuestMemory.IGuestReadPacketSource.CurrentPacket(out int queue, out ulong submission, out ulong packet)
    {
        queue = QueueId;
        submission = SubmitId;
        packet = _packetAddress;
    }
    // The deferred dispatch runs of the stream thread, the rollback a handler asked for, and the raw shader register
    // mirror's undo log while a run is open.
    private IDeferredDispatchRuns? _runs;
    private DeferredRewind? _rewind;
    private readonly List<(uint Offset, uint Value, bool Written)> _runUndo = new();

    // Since this queue's last command-processor write: a read answered from a value not yet landed, or a partial flush,
    // cache action or acquire. Either makes the next write a "work before me is done" signal the guest may act on, so the
    // host keeps it CPU-visible and in its stream position with the labels before it; on the console a plain WRITE_DATA
    // waits for nothing and publishes nothing for the CPU.
    private bool _cpWriteCausal;

    private void NoteCausalRead() => _cpWriteCausal = true;

    // SHARPEMU_METAL_V2_CP_WRITE_DEVICE_ORDER=verify (the host sets CpWriteOrderVerify): every read answered from bytes
    // not yet landed counts where it is answered (the host's unlanded command-processor bytes and held copies, this
    // queue's pending-label table), on any queue. A write this queue does not flag causal, made after that count moved
    // since its previous write, is a suspect: a causal read site the interpreter does not flag. The count is global, so
    // another queue's read can raise a suspect too (a lead, never a miss); reads the GPU makes at execution (indirect
    // arguments, resources) are not counted.
    public static bool CpWriteOrderVerify { get; set; }

    private static long _pendingAnswers;
    private static long _cpWriteOrderSuspects;
    private static ulong _lastPendingAnswerAddress;
    private static int _lastPendingAnswerSize;
    private long _pendingAnswersAtWrite = Interlocked.Read(ref _pendingAnswers);

    /// <summary>A read answered from bytes not yet landed (verify only).</summary>
    public static void NotePendingAnswer(ulong address, int size)
    {
        if (!CpWriteOrderVerify)
        {
            return;
        }

        _lastPendingAnswerAddress = address;
        _lastPendingAnswerSize = size;
        Interlocked.Increment(ref _pendingAnswers);
    }

    /// <summary>Unflagged command-processor writes made after a read answered from bytes not yet landed (verify only).</summary>
    public static long TakeCpWriteOrderSuspects() => Interlocked.Exchange(ref _cpWriteOrderSuspects, 0);

    private static int _cpWriteOrderSuspectLogged;

    // The global barrier (a CP write after it is causal), then (with release) ReleaseShaderWrites, as one host call.
    private void EmitOrderingBarrier(bool release)
    {
        _cpWriteCausal = true;
        _host.OrderShaderWrites(barrier: true, release);
    }

    private bool TakeCommandProcessorWriteCausal()
    {
        var causal = _cpWriteCausal;
        _cpWriteCausal = false;
        if (CpWriteOrderVerify)
        {
            var answers = Interlocked.Read(ref _pendingAnswers);
            if (!causal && answers != _pendingAnswersAtWrite)
            {
                Interlocked.Increment(ref _cpWriteOrderSuspects);
                if (Interlocked.Exchange(ref _cpWriteOrderSuspectLogged, 1) == 0)
                {
                    Console.Error.WriteLine(
                        $"[LOADER][WARN] command_stream.cp_write_order_suspect queue={QueueId} " +
                        $"read=0x{_lastPendingAnswerAddress:X16} size={_lastPendingAnswerSize}: a command-processor write " +
                        "not flagged causal followed a read answered from bytes not yet landed.");
                }
            }

            _pendingAnswersAtWrite = answers;
        }

        return causal;
    }

    // The last packets this interpreter walked, so a stream that leaves its
    // packet boundaries says how it got there instead of only where it stopped.
    private readonly PacketTraceEntry[] _packetTrace = new PacketTraceEntry[32];
    private int _packetTraceCount;

    private struct PacketTraceEntry
    {
        public ulong Serial;
        public ulong Address;
        public uint Offset;
        public uint Header;
        public uint Length;
        public uint Consumed;
        public int Depth;
        public PacketTraceOutcome Outcome;
    }

    private enum PacketTraceOutcome : byte
    {
        Advanced,
        Filler,
        Predicated,
        DeferredAdvance,
        Suspended,
        Chained,
        Popped,
    }

    private void Trace(PacketTraceOutcome outcome, in PacketCursor cursor, uint offset,
        uint header, uint length, uint consumed, int depth)
    {
        _packetTrace[_packetTraceCount++ % _packetTrace.Length] = new PacketTraceEntry
        {
            Serial = _packetSerial,
            Address = cursor.Address,
            Offset = offset,
            Header = header,
            Length = length,
            Consumed = consumed,
            Depth = depth,
            Outcome = outcome,
        };
    }

    // An unknown opcode means either this interpreter walked off the packet grid
    // or the words under the cursor are not the ones it was handed. Reading the
    // header again separates the two: a guest that rebuilds a command buffer it
    // has already submitted changes it between two reads microseconds apart, and
    // the trace above then describes a stream that no longer exists.
    private string DescribeConcurrentRewrite(ulong packetAddress, uint header)
    {
        Span<byte> word = stackalloc byte[sizeof(uint)];
        if (!_host.TryReadGuest(packetAddress, word))
        {
            return string.Empty;
        }

        var reread = BinaryPrimitives.ReadUInt32LittleEndian(word);
        return reread == header
            ? string.Empty
            : $" The guest rewrote this packet while it was being read: header=0x{header:X8} is now 0x{reread:X8}.";
    }

    private void DumpPacketTrace()
    {
        var count = Math.Min(_packetTraceCount, _packetTrace.Length);
        Console.Error.WriteLine($"[GPU][FATAL] The last {count} packets this queue walked, oldest first:");
        var first = _packetTraceCount - count;
        for (var index = first; index < _packetTraceCount; index++)
        {
            ref var entry = ref _packetTrace[index % _packetTrace.Length];
            Console.Error.WriteLine(
                $"\tserial={entry.Serial} depth={entry.Depth} buffer=0x{entry.Address:X16} " +
                $"offset=0x{entry.Offset:X5} header=0x{entry.Header:X8} length={entry.Length} " +
                $"consumed={entry.Consumed} {entry.Outcome}");
        }

        if (DescribeCommandMemory() is { Length: > 0 } memory)
        {
            Console.Error.WriteLine($"[GPU][FATAL] {memory}");
        }

        DumpWritesOverWalk();
    }

    public GpuCommandInterpreter(ICommandStreamHost host, int queueId, int interruptEventId)
    {
        _host = host;
        _indirectArguments = new(host);
        QueueId = queueId;
        InterruptEventId = interruptEventId;
        TypedRegisters = new RegisterBanks(host.Fatal);
        UsePacketBlocks = PacketBlockReads.Enabled && host.SupportsCommandBlocks;
    }

    private readonly IndirectArgumentWindow _indirectArguments;
    internal bool RunsNativeCommands => ReferenceEquals(_packetHandlers, PacketDispatchTable.Opcodes);
    internal IndirectArgumentWindow? IndirectArguments => RunsNativeCommands &&
        _host.IndirectArgumentWrites is not null ? _indirectArguments : null;

    public int QueueId { get; }

    public bool CompletionLabelsRequireGpu { get; set; }

    internal void SetPacketHandlers(PacketHandler?[] handlers)
    {
        if (handlers.Length != 256)
            throw new ArgumentException("A packet dispatch table must contain 256 entries.", nameof(handlers));
        _packetHandlers = handlers;
    }

    public int InterruptEventId { get; }

    public bool IsComputeQueue => InterruptEventId >= ComputeQueueBase;

    // SHARPEMU_END_OF_PIPE_SOFT_WAITS: the releases of every queue, set by the command stream queue; null when off.
    internal EndOfPipeLandings? Landings { get; set; }

    // Set by the command stream queue for each slice: another queue's head may run now, and the newest completed GPU tick.
    internal bool MayDeferForLanding { get; set; }

    internal ulong CompletedGpuTick { get; set; }

    // The release the last slice stopped for, or null, and when its soft wait began; the queue keeps such a head runnable,
    // behind the other queues, until the same deadline.
    internal EndOfPipeLanding? TakeLandingDeferral(out long since)
    {
        since = _softWait?.Since ?? 0;
        if (!_suspendedForLanding || _softWait is null)
        {
            return null;
        }

        _suspendedForLanding = false;
        return _softWait.Landing;
    }

    public CommandRegisterBanks Registers { get; } = new();

    // The typed banks the render executor reads; the dictionaries feed the translation they replace.
    public RegisterBanks TypedRegisters { get; }

    public ulong SubmitId { get; set; }

    public uint IndexTypeAndSize { get; private set; }

    public uint IndexBufferSize { get; private set; }

    public ulong IndexBaseAddress { get; private set; }

    public ulong DrawIndirectArgumentsBase { get; private set; }

    public ulong DispatchIndirectArgumentsBase { get; private set; }

    // Persistent draw state (NUM_INSTANCES). Indirect draws update it for later draws as
    // IndirectInstanceInherit says; with All, one resolved on the GPU leaves the count in
    // guest memory, read only if a later draw needs it.
    public uint InstanceCount
    {
        get
        {
            if (_deferredInstanceCountAddress != 0)
            {
                _instanceCount = ReadDeferredInstanceCount();
                _deferredInstanceCountAddress = 0;
            }

            return _instanceCount;
        }
        private set
        {
            _instanceCount = value;
            _deferredInstanceCountAddress = 0;
        }
    }

    private uint _instanceCount = 1;
    private ulong _deferredInstanceCountAddress;

    public uint DrawIndexOffset { get; private set; }

    public uint UserDataMarker { get; private set; }

    public bool PredicateSkip { get; private set; }

    public bool ConditionalWaitEnabled { get; private set; }

    public FlipRequest PendingFlip { get; private set; }

    public uint ConstantEngineCount { get; private set; }

    public uint DrawEngineCount { get; private set; }

    public bool ConstantEngineComplete { get; set; }

    // One bank for every command processor of a queue set: a query's begin and end dumps may run
    // on different queues, and the end must still read later than the begin or the pair counts no
    // samples. CommandStreamQueue shares one bank across its interpreters; a lone one owns its own.
    private readonly ulong[] _syntheticOcclusionCounters = new ulong[4];

    // The counter of a host with no occlusion counter: one for every interpreter, never reset.
    private static long _hostlessOcclusionCounter;

    internal ulong[] SyntheticOcclusionCounterBank
    {
        init => _syntheticOcclusionCounters = value.Length == 4
            ? value
            : throw new ArgumentException("The occlusion counter bank holds four counters.", nameof(value));
    }

    private ulong _occlusionCounterStart;
    private int _selectedOcclusionCounter;
    private uint _occlusionDumpStrideBytes = 16;
    private uint _occlusionDumpInstanceMask = 0xFFFF;

    public ulong SyntheticOcclusionCounter => _syntheticOcclusionCounters[_selectedOcclusionCounter];

    private static long _occlusionWrites;
    private static long _pixelPipeStatControls;
    private static long _pixelPipeStatResets;
    private static long _predicationClears;
    private static long _predicationBoolWaiting;
    private static long _predicationBoolUnpredicated;

    public static string TakePredicationReport() =>
        FormattableString.Invariant($"[PERF][PREDICATION] occlusion_writes={Interlocked.Exchange(ref _occlusionWrites, 0)} clears={Interlocked.Exchange(ref _predicationClears, 0)} ") +
        FormattableString.Invariant($"bool_wait_flushes={Interlocked.Exchange(ref _predicationBoolWaiting, 0)} bool_unpredicated={Interlocked.Exchange(ref _predicationBoolUnpredicated, 0)} ") +
        FormattableString.Invariant($"stat_control={Interlocked.Exchange(ref _pixelPipeStatControls, 0)} stat_reset={Interlocked.Exchange(ref _pixelPipeStatResets, 0)} ") +
        FormattableString.Invariant($"count_control_writes={Interlocked.Exchange(ref global::SharpEmu.Libs.Gpu.GpuCommands.Registers.RegisterWriters.DbCountControlWrites, 0)} count_control_last=0x{Interlocked.Read(ref global::SharpEmu.Libs.Gpu.GpuCommands.Registers.RegisterWriters.DbCountControlLastValue):X}");

    public ulong AtomicReturnMeData { get; private set; }

    public bool AtomicReturnMeValid { get; private set; }

    public ulong AtomicReturnPfpData { get; private set; }

    public bool AtomicReturnPfpValid { get; private set; }

    public ReadOnlySpan<uint> ConstantRam => _constantRam;

    public void Reset()
    {
        var before = TypedRegisters.Context;
        _lastWriteLength = 0;
        _displayWaitAddress = 0;
        // A register reset leaves labels in memory as they are; only this queue's own soft wait ends.
        EndSoftWait();
        IndirectArguments?.Clear();
        Registers.Reset();
        TypedRegisters.Reset();
        LoadContextDefaults();
        IndexTypeAndSize = 0;
        IndexBufferSize = 0;
        UserDataMarker = 0;
        DrawIndirectArgumentsBase = 0;
        DispatchIndirectArgumentsBase = 0;
        _drawIndirectBaseSetBy = default;
        _dispatchIndirectBaseSetBy = default;
        Array.Clear(_constantRam);
        if (Rendering.ScissorTrace.Instance is { Active: true } trace)
            trace.ContextOperation(SubmitId, QueueId, 0, "Reset", TypedRegisters, before);
    }

    // The queue-reset packets also drop the index base, the instance count and the wait condition.
    public void ResetForQueueReset()
    {
        Reset();
        IndexBaseAddress = 0;
        InstanceCount = 1;
        DrawIndexOffset = 0;
        ConditionalWaitEnabled = false;
        _host.OnQueueReset(QueueId);
    }

    public void ResetCounters()
    {
        DrawEngineCount = 0;
        ConstantEngineCount = 0;
        ConstantEngineComplete = false;
    }

    public void SetFlip(FlipRequest flip) => PendingFlip = flip;

    public SubmissionProgress Process(PacketCursorStack execution, ulong address, uint dwordCount,
        ReadOnlyMemory<byte> commandBytes = default, IReadOnlyDictionary<ulong, byte[]>? registerTables = null,
        bool commandBytesPacketsOnly = false)
    {
        if (_execution is not null)
        {
            throw _host.Fatal($"The command interpreter is already running a stream: queue={QueueId}.");
        }

        if (execution.IsEmpty && dwordCount != 0)
        {
            IndirectArguments?.Clear();
            execution.Push(new PacketCursor(address, dwordCount, ringChunkBase: address));
        }

        execution.Suspended = false;
        execution.SuspendCondition = CommandWaitCondition.Unknown;
        execution.MadeProgress = false;
        execution.Yielded = false;
        _yieldRequested = false;
        _suspendedForLanding = false;
        // A soft wait of a submission that will not run again (dropped, cancelled or discarded) ends here.
        if (_softWait is { } soft && !ReferenceEquals(soft.Execution, execution))
        {
            EndSoftWait();
        }
        // Forwarding is local to this slice, never a cached signal from an older submission.
        _lastWriteLength = 0;
        _dispatchMayOverlap = false;
        // So is whatever was copied out of a command buffer: the guest may have stored into it since.
        BeginPacketBlockSlice();
        // Who asked, for a failed guest read's report (the split GPU process): this walker's current packet.
        SharpEmu.HLE.GuestMemory.GuestReadContext.SetPacketSource(this);
        _sliceStartTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        _pendingCommands = _host.CommandSignal;
        _packetWindowGeneration++;
        _submittedCommands = commandBytes;
        _submittedRegisterTables = registerTables;
        _submittedTablesFromCopy = !commandBytes.IsEmpty && !commandBytesPacketsOnly;
        _submittedCommandAddress = address;
        _execution = execution;
        _runs = _host.DispatchRuns;
        try
        {
            var native = RunsNativeCommands;
            if (native) _commandStamps.Begin(TypedRegisters);
            // The per-packet diagnostics need every packet to go through the general loop. With packet blocks on, the root
            // comes from the submit-time copy only when blocks would serve it from there too.
            var direct = native && QueueId == 0 && !RenderPhaseProfile.Enabled && !Diagnostics.PacketHandlerTally.Enabled &&
                !PacketProfile.Enabled && !CommandStreamQueue.TraceBoundaryWaits && !CommandProcessorWriteHistory.Reuse &&
                (ServeRootFromCopy || !UsePacketBlocks) &&
                !SharpEmu.HLE.Diagnostics.LiveComparison.IsActive(SharpEmu.HLE.Diagnostics.LiveComparison.NoDirectPackets) && !commandBytes.IsEmpty &&
                (ulong)commandBytes.Length == (ulong)dwordCount * sizeof(uint) && address <= ulong.MaxValue - (ulong)commandBytes.Length;
            RunPackets(execution, 0, direct ? MemoryMarshal.Cast<byte, uint>(commandBytes.Span) : default);
        }
        finally
        {
            TypedRegisters.EndCommandStamps();
            if (execution.IsEmpty) IndirectArguments?.Clear();
            _execution = null;
            _submittedCommands = default;
            _submittedRegisterTables = null;
            _submittedTablesFromCopy = false;
        }

        return execution.IsEmpty ? SubmissionProgress.Complete : SubmissionProgress.Blocked;
    }

    // Runs a nested buffer to completion before the calling packet finishes.
    public void RunIndirectBuffer(ulong address, uint dwordCount)
    {
        var execution = RequireExecution();
        if (dwordCount == 0)
        {
            return;
        }

        if (execution.Depth >= PacketCursorStack.MaxDepth)
        {
            throw _host.Fatal($"The indirect buffer nesting is too deep: depth={execution.Depth} address=0x{address:X16} dwords={dwordCount}.");
        }

        var stopDepth = execution.Depth;
        _host.NoteCalledCommands(address, dwordCount);
        ReadBehindEarlierWork(address, dwordCount);
        execution.Push(new PacketCursor(address, dwordCount, ringChunkBase: address));
        RunPackets(execution, stopDepth);
    }

    // Replaces the current buffer with another one at the same depth; the chaining packet ends its buffer.
    private void ChainToBuffer(ulong address, uint dwordCount, bool followedChunkAdvance = false)
    {
        var execution = RequireExecution();
        _host.NoteCalledCommands(address, dwordCount);
        if (!followedChunkAdvance)
        {
            ReadBehindEarlierWork(address, dwordCount);
        }

        execution.Pop();
        execution.Push(new PacketCursor(address, dwordCount, ringChunkBase: address, followedChunkAdvance));
        _chainRequested = true;
    }

    // Earlier work in the stream can build the buffer a packet calls or chains to (a GPU pass that writes
    // a dispatch list). An operand read completes that work first, so the packets read next hold what it
    // wrote. A ring chunk the guest still appends to is read as it is written.
    //
    // The console's command processor fetches a called buffer ahead of the work before it, so a buffer
    // the GPU writes is read after that work only when the stream makes the command processor wait in
    // between (a wait, an acquire, a partial flush, PFP_SYNC_ME, a command-processor write). Without such
    // a packet since the last read behind earlier work, nothing the work still queued here writes can be
    // the buffer, and the call reads it as any packet is read: bytes the GPU owns or a queued
    // command-processor write covers still wait. Grand Theft Auto V street: command-thread round trips
    // 10.7-12.3k -> 3.5k per 2 s, 31.4 -> 33.4 median fps (means 31.3 -> 35.0), interleaved runs.
    // SHARPEMU_CALL_READ_BEHIND=all reads behind earlier work at every call.
    private static readonly bool CallsReadBehindAllWork =
        Environment.GetEnvironmentVariable("SHARPEMU_CALL_READ_BEHIND") == "all";

    // Set by a packet that may order earlier work before the command processor's reads; cleared by
    // the read behind that work. Kept across submissions: an ordering packet at the end of one
    // submission still covers a call at the start of the next.
    private bool _callReadsBehindWork = true;

    // Packets that order no earlier work before what the command processor reads next: state, draws,
    // dispatches, the end-of-pipe signals (a release writes its label once the work before it is
    // done, but the command processor does not wait for it; a wait on that label does) and a rewind
    // (it waits for the CPU to finish writing the buffer, not for the GPU). Grand Theft Auto V ends
    // nearly every buffer it calls with a fence release, and two thirds of its calls follow a rewind.
    internal static bool LeavesCallReadUnordered(uint opcode, uint header) =>
        DispatchOverlap.Keeps(opcode, header) || opcode switch
        {
            PacketOpcode.Nop => PacketHeader.CustomCode(header) is PacketCustomCode.DrawIndexAuto or PacketCustomCode.ReleaseMemory,
            PacketOpcode.DrawIndex2 or PacketOpcode.DrawIndexAuto or PacketOpcode.DrawIndexOffset2 or PacketOpcode.DrawIndirect or
                PacketOpcode.DrawIndexIndirect or PacketOpcode.DrawIndirectMulti or PacketOpcode.DrawIndexIndirectMulti or
                PacketOpcode.DrawIndexMultiAuto or PacketOpcode.IndexType or PacketOpcode.IndexBase or
                PacketOpcode.IndexBufferSize or PacketOpcode.NumInstances or PacketOpcode.ReleaseMemory or
                PacketOpcode.EventWriteEndOfPipe or PacketOpcode.EventWriteEndOfShader or PacketOpcode.Rewind => true,
            _ => false,
        };

    // The read names the whole buffer, so a host that waits for that work brings all of it in at once.
    private void ReadBehindEarlierWork(ulong address, uint dwordCount)
    {
        if (!_callReadsBehindWork && !CallsReadBehindAllWork)
        {
            return;
        }

        _callReadsBehindWork = false;
        Span<byte> first = stackalloc byte[sizeof(uint)];
        var span = CommandSpan(address, BufferEnd(address, dwordCount));
        _ = CallsReadBehindAllWork
            ? _host.TryReadCommandSpan(address, first, span, operand: true)
            : _host.TryReadCalledCommands(address, first, span, (ulong)dwordCount * sizeof(uint));
    }

    // The most of a command buffer one read names to the host (ICommandStreamHost.TryReadCommandSpan).
    internal const ulong MaxCommandSpanBytes = 1UL << 20;

    private static ulong BufferEnd(ulong address, uint dwordCount) => address + (ulong)dwordCount * sizeof(uint);

    // The bytes from the address to the end of its buffer, bounded; zero when the address is at or past the end.
    private static ulong CommandSpan(ulong address, ulong bufferEnd) =>
        bufferEnd > address ? Math.Min(bufferEnd - address, MaxCommandSpanBytes) : 0;

    public void Suspend() => SuspendOn(CommandWaitCondition.Unknown);

    /// <summary>
    /// Suspends this submission and records what it is waiting for, so the queue can
    /// wake it when that alone changes instead of re-running every blocked head.
    /// </summary>
    public void SuspendOn(in CommandWaitCondition condition)
    {
        var execution = RequireExecution();
        execution.Suspended = true;
        execution.SuspendCondition = condition;
        if (DsTrace.Gpu)
        {
            DsEmitSuspend(in condition);
        }
    }

    // DSTRACE CPS: the compare operands of the memory wait about to suspend. Only the
    // queue's own (worker) thread runs this interpreter, so plain fields suffice.
    private bool _dsHasWaitOperands;
    private ulong _dsWaitReference;
    private ulong _dsWaitMask;
    private uint _dsWaitFunction;
    private ulong _dsWaitCurrent;

    private void DsNoteWaitOperands(ulong reference, ulong mask, uint function, ulong current)
    {
        _dsWaitReference = reference;
        _dsWaitMask = mask;
        _dsWaitFunction = function;
        _dsWaitCurrent = current;
        _dsHasWaitOperands = true;
    }

    private void DsEmitSuspend(in CommandWaitCondition condition)
    {
        var hasOperands = _dsHasWaitOperands;
        _dsHasWaitOperands = false;
        if (!DsTrace.Armed)
        {
            return;
        }

        DsTrace.Emit(
            DsEv.CPS,
            (ulong)QueueId,
            (ulong)condition.Kind,
            condition.Address,
            hasOperands ? _dsWaitReference : 0,
            hasOperands ? _dsWaitMask : 0,
            hasOperands ? _dsWaitFunction : 0,
            hasOperands ? _dsWaitCurrent : 0);
    }

    // A paired wait must still observe this queue's immediate label store when the CPU
    // resets the live address for the next frame between the two packets (Dead Cells).
    private bool TryReadOwnWrite(ulong address, bool is64Bit, out ulong value)
    {
        value = 0;
        if (address != _lastWriteAddress || _packetSerial - _lastWritePacket > 2 ||
            _lastWriteLength < (is64Bit ? sizeof(ulong) : sizeof(uint)) || _lastWriteIsImmediate?.Invoke() == false)
        {
            return false;
        }
        value = is64Bit ? _lastWriteValue : (uint)_lastWriteValue;
        return true;
    }

    private PacketCursorStack RequireExecution() =>
        _execution ?? throw _host.Fatal($"No command stream is running: queue={QueueId}.");

    private void RunPackets(PacketCursorStack execution, int stopDepth, ReadOnlySpan<uint> submitted = default)
    {
        while (execution.Depth > stopDepth)
        {
            if (_pendingCommands.IsRaised)
            {
                _host.RunPendingCommands();
            }

            var cursorIndex = execution.Depth - 1;
            ref var cursor = ref execution.At(cursorIndex);
            if (cursor.Offset > cursor.DwordCount)
            {
                DumpPacketTrace();
                throw _host.Fatal($"The packet cursor is past its buffer: offset={cursor.Offset} dwords={cursor.DwordCount} address=0x{cursor.Address:X16}.");
            }

            if (cursor.DeferredAdvance != 0)
            {
                if (cursor.DeferredAdvance > cursor.Remaining)
                {
                    DumpPacketTrace();
                    throw _host.Fatal($"The deferred advance is past the buffer: advance={cursor.DeferredAdvance} remaining={cursor.Remaining} address=0x{cursor.Address:X16}.");
                }

                Trace(PacketTraceOutcome.DeferredAdvance, in cursor, cursor.Offset, 0, 0,
                    cursor.DeferredAdvance, cursorIndex);
                cursor.Offset += cursor.DeferredAdvance;
                cursor.DeferredAdvance = 0;
                execution.MadeProgress = true;
                continue;
            }

            if (cursor.Offset == cursor.DwordCount)
            {
                // A run belongs to its buffer; it closes before the buffer does.
                if (_runs is { Active: true } && CloseRun(execution))
                {
                    continue;
                }

                Trace(PacketTraceOutcome.Popped, in cursor, cursor.Offset, 0, 0, 0, cursorIndex);
                execution.Pop();
                continue;
            }

            var packetAddress = cursor.Address + ((ulong)cursor.Offset * sizeof(uint));
            if (CommandProcessorWriteHistory.Reuse)
            {
                CommandProcessorWriteHistory.CurrentPacket = packetAddress;
            }

            if (CommandStreamQueue.TraceBoundaryWaits)
            {
                LastPacketAddress = packetAddress;
                LastPacketDepth = cursorIndex;
            }

            // The header and the body of a packet are consecutive, and almost every
            // packet is short, so one read of a small window covers both. Reading the
            // header on its own first doubled the number of guest reads the command
            // stream makes, and a guest read is not free: the backend has to decide
            // whether the GPU may still be writing those bytes.
            ReadOnlySpan<uint> window;
            // Only the submitted root has immutable bytes. A chain can replace the cursor at the same depth.
            var root = cursorIndex == 0 && cursor.DwordCount == submitted.Length && cursor.Address == _submittedCommandAddress &&
                !cursor.FollowedChunkAdvance;
            if (root)
            {
                window = submitted[(int)cursor.Offset..];
                if (RunSubmittedPackets(execution, ref cursor, window))
                {
                    if (YieldsNow(execution))
                    {
                        return;
                    }

                    continue;
                }

                if (UsePacketBlocks)
                {
                    SubmittedCopyServes++;
                }
            }
            else
            {
                using var read = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.CommandPacketRead);
                window = ReadPacketWindow(cursorIndex, in cursor, packetAddress);
            }

            var header = window[0];
            if (CommandStreamQueue.TraceBoundaryWaits)
            {
                LastPacketWords = (header, window.Length > 1 ? window[1] : 0u, window.Length > 2 ? window[2] : 0u, window.Length > 3 ? window[3] : 0u);
            }

            if (PacketProfile.Enabled)
            {
                PacketProfile.RecordHeaderRead();
            }
            _packetSerial++;
            var total = cursor.DwordCount;
            var remaining = cursor.Remaining;
            var offset = cursor.Offset;

            if (header == PacketHeader.FillerHeader || PacketHeader.IsHeaderOnlyNop(header))
            {
                Trace(PacketTraceOutcome.Filler, in cursor, offset, header, 1, 1, cursorIndex);
                cursor.Offset++;
                execution.MadeProgress = true;
                continue;
            }

            // Ring memory the guest has not written yet; retry after it appends more.
            if (header == 0 && cursor.FollowedChunkAdvance)
            {
                if (_runs is { Active: true } && CloseRun(execution))
                {
                    continue;
                }

                GpuStreamDiagnostics.RecordRingSuspend();
                execution.Suspended = true;
                execution.SuspendCondition = new CommandWaitCondition(CommandWaitKind.RingAppend);
                return;
            }

            if (StrictHeaders && PacketHeader.PacketType(header) != 3)
            {
                ReportStreamContext("Strict header check");
                throw _host.Fatal(
                    $"The packet header is not type 3: offset=0x{offset:X5} header=0x{header:X8} " +
                    $"type={PacketHeader.PacketType(header)} address=0x{packetAddress:X16}.");
            }

            if (remaining < 2)
            {
                DumpPacketTrace();
                throw _host.Fatal($"The packet is shorter than two dwords: offset=0x{offset:X5} header=0x{header:X8} address=0x{packetAddress:X16}.");
            }

            var length = PacketHeader.Length(header);
            if (length > remaining)
            {
                DumpPacketTrace();
                throw _host.Fatal($"The packet is longer than the buffer: offset=0x{offset:X5} header=0x{header:X8} length={length} remaining={remaining} address=0x{packetAddress:X16}.");
            }

            if (PacketHeader.IsPredicated(header) && PredicateSkip)
            {
                Trace(PacketTraceOutcome.Predicated, in cursor, offset, header, length, length, cursorIndex);
                TraceSkippedPackets("predicated", packetAddress, length, PacketHeader.Opcode(header));
                cursor.Offset += length;
                execution.MadeProgress = true;
                continue;
            }

            var opcode = PacketHeader.Opcode(header);
            // Only a wait or an inert NOP/marker may separate the store and its paired wait.
            // Draws, dispatches and transfers may produce a newer GPU value at the same address.
            if (opcode is not (PacketOpcode.WaitRegisterMemory or PacketOpcode.WaitRegisterMemory64) &&
                !(opcode == PacketOpcode.Nop && PacketHeader.CustomCode(header) is
                    0 or PacketCustomCode.PushMarker or PacketCustomCode.PopMarker or
                    PacketCustomCode.WaitMemory32 or PacketCustomCode.WaitMemory64))
            {
                _lastWriteLength = 0;
            }
            if (_dispatchMayOverlap && !DispatchOverlap.Keeps(opcode, header))
            {
                _dispatchMayOverlap = false;
            }

            if (!_callReadsBehindWork && !LeavesCallReadUnordered(opcode, header))
            {
                _callReadsBehindWork = true;
            }

            var handler = _packetHandlers[opcode];
            if (handler is null)
            {
                DumpUnknownPacket(cursor, offset);
                DumpPacketTrace();
                throw _host.Fatal(
                    $"The packet opcode is unknown: offset=0x{offset:X5} header=0x{header:X8} " +
                    $"opcode=0x{opcode:X2} address=0x{packetAddress:X16}.{DescribeConcurrentRewrite(packetAddress, header)}");
            }

            // The window already holds the body unless the packet is a long one.
            ReadOnlySpan<uint> payload;
            if (length <= (uint)window.Length)
            {
                payload = window.Slice(1, (int)(length - 1));
            }
            else
            {
                using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.CommandPacketRead))
                {
                    payload = ReadPayload(cursorIndex, packetAddress, length - 1, remaining,
                        cursor.FollowedChunkAdvance ? 0 : BufferEnd(cursor.Address, cursor.DwordCount));
                }
            }

            if (!KeepsPacketWindows(header, payload))
            {
                _packetWindowGeneration++;
            }

            // Any packet but a run packet closes an open run first, and breaks the chain of same-program dispatches that
            // opens one.
            if (_runs is { } runs && (!IsRunPacket(header, payload) || (_indirectArguments.HasReads &&
                opcode == PacketOpcode.EventWrite && (payload[0] & 0x3Fu) is 0x07 or 0x0F or 0x10)))
            {
                runs.BreakChain();
                if (runs.Active && CloseRun(execution))
                {
                    continue;
                }
            }

            var packet = new PacketContext(header & ~1u, packetAddress, offset, remaining, total);
            _packetAddress = packetAddress;
            uint consumed;
            var packetStarted = PacketProfile.Enabled ? Stopwatch.GetTimestamp() : 0;
            var handlerStarted = SharpEmu.Libs.Diagnostics.PacketHandlerTally.Enabled ? Stopwatch.GetTimestamp() : 0;
            var waitedBefore = SharpEmu.Libs.Diagnostics.PacketHandlerTally.WaitedTicks;
            using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.CommandPacketHandler))
            {
                var run = header == PacketHeader.Make(5, PacketOpcode.DrawIndexIndirect)
                    ? TryDrawIndexedRun(in packet, root ? window : RunWords(cursorIndex, in cursor, in packet)) : 0;
                consumed = run == 0 ? handler(this, in packet, payload) + 1 : (uint)run * 5;
                if (run > 1)
                    _packetSerial += (uint)run - 1;
            }

            if (packetStarted != 0)
            {
                PacketProfile.RecordPacket(opcode, Stopwatch.GetTimestamp() - packetStarted);
            }

            if (handlerStarted != 0)
            {
                SharpEmu.Libs.Diagnostics.PacketHandlerTally.Note(opcode, header,
                    Stopwatch.GetTimestamp() - handlerStarted - (SharpEmu.Libs.Diagnostics.PacketHandlerTally.WaitedTicks - waitedBefore));
            }

            // The handler closed a run whose member was poisoned; the packets run again from the rollback point.
            if (_rewind is { } rewind)
            {
                _rewind = null;
                ApplyRewind(execution, rewind);
                continue;
            }

            // The header's count is the size of the packet, so a handler that
            // reports fewer dwords than its own header declares has not consumed
            // the whole packet: advancing by its count would resume inside the
            // body and read an operand as the next header. Several handlers
            // return a fixed size for the variant they know (the register NOP
            // offsets, the semaphore, the atomic), and a longer encoding of the
            // same packet would walk the stream off its boundaries from there on.
            // COND_EXEC is the one packet that reports more on purpose, because
            // it skips the packets it covers.
            if (consumed < length)
            {
                consumed = length;
            }

            if (consumed > remaining)
            {
                DumpPacketTrace();
                throw _host.Fatal($"The handler consumed more than the buffer holds: consumed={consumed} remaining={remaining} header=0x{header:X8} address=0x{packetAddress:X16}.");
            }

            if (execution.Suspended)
            {
                Trace(PacketTraceOutcome.Suspended, in execution.At(cursorIndex), offset, header,
                    length, consumed, cursorIndex);
                if (execution.Depth > cursorIndex + 1 && !_chainRequested)
                {
                    execution.At(cursorIndex).DeferredAdvance = consumed;
                }

                _chainRequested = false;
                return;
            }

            if (_chainRequested)
            {
                Trace(PacketTraceOutcome.Chained, in execution.At(cursorIndex), offset, header,
                    length, consumed, cursorIndex);
                _chainRequested = false;
                execution.MadeProgress = true;
                continue;
            }

            if (execution.Depth != cursorIndex + 1)
            {
                throw _host.Fatal($"The cursor stack changed under a packet: depth={execution.Depth} expected={cursorIndex + 1} header=0x{header:X8}.");
            }

            Trace(PacketTraceOutcome.Advanced, in execution.At(cursorIndex), offset, header,
                length, consumed, cursorIndex);
            execution.At(cursorIndex).Offset += consumed;
            execution.MadeProgress = true;
            if (YieldsNow(execution))
            {
                return;
            }
        }
    }

    private static bool IsInertNop(uint customCode, uint length, ReadOnlySpan<uint> payload) => customCode switch
    {
        PacketCustomCode.Zero => !(length == 17 && payload[0] == VideoOutExports.WaitFlipPadMagic) &&
            !((payload[0] & 0xFFFF_0000u) == MarkerMagic && MarkerHasSideEffect(payload[0] & 0xFFFu)),
        PacketCustomCode.PushMarker or PacketCustomCode.PopMarker => true,
        _ => false,
    };

    // These handlers cannot change the cursor stack or suspend. Leave predicate checks, run closure
    // and malformed packets to the general loop, including table reads that could rewind an open run.
    // What the general loop records per packet (the packet trace, the dispatch overlap mark, the call
    // read order) is recorded here as well.
    private bool RunSubmittedPackets(PacketCursorStack execution, ref PacketCursor cursor, ReadOnlySpan<uint> words)
    {
        var start = cursor.Offset;
        while (!words.IsEmpty)
        {
            var header = words[0];
            var offset = cursor.Offset;
            uint consumed = 1;
            if (header != PacketHeader.FillerHeader && !PacketHeader.IsHeaderOnlyNop(header))
            {
                if (StrictHeaders && PacketHeader.PacketType(header) != 3) break;
                var length = PacketHeader.Length(header);
                if (length > words.Length || PacketHeader.IsPredicated(header)) break;
                var opcode = PacketHeader.Opcode(header);
                var payload = words.Slice(1, (int)length - 1);
                if (opcode == PacketOpcode.Nop)
                {
                    if (!IsInertNop(PacketHeader.CustomCode(header), length, payload)) break;
                }
                else if (opcode is PacketOpcode.SetUserConfigRegister or PacketOpcode.SetUserConfigRegisterIndex or
                    PacketOpcode.SetShaderRegisterIndirect or PacketOpcode.SetContextRegisterIndirect or PacketOpcode.SetUserConfigRegisterIndirect)
                {
                    if (_runs is { Active: true } or { IsOpen: true }) break;
                }
                else if (opcode is not (PacketOpcode.SetShaderRegister or PacketOpcode.IndexBase or
                    PacketOpcode.IndexBufferSize or PacketOpcode.IndexType or PacketOpcode.NumInstances or PacketOpcode.SetBase)) break;

                if (_runs is { } runs && !IsRunPacket(header, payload))
                {
                    if (runs.Active) break;
                    runs.BreakChain();
                }

                if (opcode != PacketOpcode.Nop) _lastWriteLength = 0;
                if (_dispatchMayOverlap && !DispatchOverlap.Keeps(opcode, header)) _dispatchMayOverlap = false;
                if (!_callReadsBehindWork && !LeavesCallReadUnordered(opcode, header)) _callReadsBehindWork = true;
                _packetAddress = cursor.Address + (ulong)offset * sizeof(uint);
                var packet = new PacketContext(header, _packetAddress, offset, cursor.Remaining, cursor.DwordCount);
                _packetSerial++;
                consumed = opcode switch
                {
                    PacketOpcode.SetShaderRegister => SetShaderRegisterPacket(in packet, payload),
                    PacketOpcode.SetUserConfigRegister or PacketOpcode.SetUserConfigRegisterIndex => SetUserConfigRegisterPacket(in packet, payload),
                    PacketOpcode.SetShaderRegisterIndirect => SetShaderRegisterTablePacket(in packet, payload),
                    PacketOpcode.SetContextRegisterIndirect => SetContextRegisterTablePacket(in packet, payload),
                    PacketOpcode.SetUserConfigRegisterIndirect => SetUserConfigRegisterTablePacket(in packet, payload),
                    PacketOpcode.IndexBase => IndexBasePacket(in packet, payload),
                    PacketOpcode.IndexBufferSize => IndexBufferSizePacket(in packet, payload),
                    PacketOpcode.IndexType => IndexTypePacket(in packet, payload),
                    PacketOpcode.NumInstances => SetInstanceCountPacket(in packet, payload),
                    PacketOpcode.SetBase => SetBasePacket(in packet, payload),
                    _ => NopPacket(in packet, payload),
                } + 1;
                // A handler that reports fewer dwords than the header declares has not consumed its packet (RunPackets).
                if (consumed < length) consumed = length;
                if (consumed > cursor.Remaining)
                {
                    DumpPacketTrace();
                    throw _host.Fatal($"The handler consumed more than the buffer holds: consumed={consumed} remaining={cursor.Remaining} header=0x{header:X8} address=0x{_packetAddress:X16}.");
                }

                Trace(PacketTraceOutcome.Advanced, in cursor, offset, header, length, consumed, 0);
            }
            else
            {
                _packetSerial++;
                Trace(PacketTraceOutcome.Filler, in cursor, offset, header, 1, 1, 0);
            }

            if (UsePacketBlocks) SubmittedCopyServes++;
            cursor.Offset += consumed;
            execution.MadeProgress = true;
            if (_yieldRequested || _pendingCommands.IsRaised) break;
            words = words[(int)consumed..];
        }

        return cursor.Offset != start;
    }

    // Set by the queue, from whichever thread delivered the wake; read between packets.
    private volatile bool _yieldRequested;

    // Another queue was woken while this one ran: stop after this whole packet, as a
    // suspend would, so its work is encoded next instead of after the rest of this
    // submission. The queue puts this submission back at its head, runnable. A
    // submission with nothing left completes instead; the request then lapses.
    private bool YieldsNow(PacketCursorStack execution)
    {
        if (!_yieldRequested || !HasPacketsLeft(execution))
        {
            return false;
        }

        _yieldRequested = false;
        execution.Suspended = true;
        execution.Yielded = true;
        execution.SuspendCondition = CommandWaitCondition.Unknown;
        return true;
    }

    private static bool HasPacketsLeft(PacketCursorStack execution)
    {
        for (var index = 0; index < execution.Depth; index++)
        {
            if (execution.At(index).Remaining > 0)
            {
                return true;
            }
        }

        return false;
    }

    internal void RequestYield() => _yieldRequested = true;

    // The packets a deferred dispatch run may hold: shader register writes in the compute range only (a rollback restores
    // the compute registers), shader register tables (an entry outside the compute range closes the run first), the events
    // that only queue a GPU barrier in stream order or do nothing, inert NOPs and markers but flips, and direct dispatches.
    private static bool IsRunPacket(uint header, ReadOnlySpan<uint> payload)
    {
        switch (PacketHeader.Opcode(header))
        {
            case PacketOpcode.EventWrite:
                return !payload.IsEmpty && IsRunEvent(payload[0]);
            case PacketOpcode.SetShaderRegister:
                return !payload.IsEmpty && (payload[0] == RegisterBankLayout.ShaderRegisterNop || payload[0] >= RunComputeRangeStart);
            case PacketOpcode.SetShaderRegisterIndirect:
            case PacketOpcode.DispatchDirect:
                return true;
            case PacketOpcode.Nop:
                var custom = PacketHeader.CustomCode(header);
                if (custom is PacketCustomCode.ShaderRegisterTable or PacketCustomCode.PushMarker or PacketCustomCode.PopMarker)
                {
                    return true;
                }

                return custom == PacketCustomCode.Zero &&
                    (payload.IsEmpty || (payload[0] & 0xFFFF_0000u) != MarkerMagic || !MarkerHasSideEffect(payload[0] & 0xFFFu));
            default:
                return false;
        }
    }

    // The cache and flush events RaiseEvent turns into a global barrier, and the ones it ignores.
    private static bool IsRunEvent(uint control)
    {
        var type = control & 0x3Fu;
        var index = (control >> 8) & 0x7u;
        return type is 0x07 or 0x0F or 0x10 or 0x0D or 0x0E or 0x12 or 0x17 or 0x18 or 0x19 or 0x1A or 0x1B ||
            (type is 0x16 or 0x31 or 0x2A or 0x2C or 0x2E && index is 0 or 7);
    }

    // COMPUTE_DISPATCH_INITIATOR, the first register of the compute range (RegisterBanks.PrepareShaderWrite).
    private const uint RunComputeRangeStart = 0x200;

    // Closes the open run; true when a poisoned member rolled the packets back (the caller continues the loop).
    private bool CloseRun(PacketCursorStack execution)
    {
        if (_runs!.Barrier() is not { } rewind)
        {
            _runUndo.Clear();
            return false;
        }

        ApplyRewind(execution, rewind);
        return true;
    }

    // Inside a handler: closes the open run; true when the handler must stop, so the loop rolls the packets back.
    private bool CloseRunInHandler()
    {
        if (_runs!.Barrier() is not { } rewind)
        {
            _runUndo.Clear();
            return false;
        }

        _rewind = rewind;
        return true;
    }

    private void ApplyRewind(PacketCursorStack execution, DeferredRewind rewind)
    {
        var depth = execution.Depth - 1;
        ref var cursor = ref execution.At(depth);
        if (depth != rewind.Depth || cursor.Address != rewind.CursorAddress)
        {
            throw _host.Fatal($"A deferred dispatch run rolled back to another buffer: depth={depth}/{rewind.Depth} address=0x{cursor.Address:X16}/0x{rewind.CursorAddress:X16}.");
        }

        for (var index = _runUndo.Count - 1; index >= rewind.RawUndoMark; index--)
        {
            var (offset, value, written) = _runUndo[index];
            Registers.Shader.Restore(offset, value, written);
        }

        _runUndo.Clear();
        const uint computeCount = RegisterBankLayout.ShaderRegisterCount - RunComputeRangeStart;
        TypedRegisters.PrepareShaderWrite(RunComputeRangeStart, computeCount);
        rewind.Compute.CopyTo(TypedRegisters.Shader.Compute);
        TypedRegisters.MarkWritten(RegisterStamps.ShaderBitsFor(RunComputeRangeStart, computeCount));
        UserDataMarker = rewind.UserDataMarker;
        cursor.Offset = rewind.Offset;
        cursor.DeferredAdvance = 0;
        _packetWindowGeneration++;
        execution.MadeProgress = true;
    }

    // The raw mirror's register before a write inside an open run.
    private void NoteRunUndo(uint offset)
    {
        var (value, written) = Registers.Shader.Peek(offset);
        _runUndo.Add((offset, value, written));
    }

    private sealed class PacketWindow
    {
        public const int CapacityDwords = 256;

        public readonly uint[] Words = new uint[CapacityDwords];
        public ulong Address;
        public uint DwordCount;
        public long Generation = -1;

        public int IndexOf(ulong packetAddress) => (int)((packetAddress - Address) / sizeof(uint));

        public bool Covers(ulong packetAddress, long generation) =>
            Generation == generation && packetAddress >= Address && packetAddress - Address < (ulong)DwordCount * sizeof(uint);

        public bool Holds(ulong packetAddress, uint packetDwords) => (uint)IndexOf(packetAddress) + packetDwords <= DwordCount;
    }

    private const ulong PacketWindowPageBytes = 0x1000;

    // The per-depth window (ObtainPacketWindow) that still holds this packet, or null.
    private PacketWindow? SharedPacketWindow(int depth, ulong packetAddress) =>
        depth < _packetWindowsByDepth.Count && _packetWindowsByDepth[depth] is var window &&
        window.Covers(packetAddress, _packetWindowGeneration) ? window : null;

    // The dwords from this packet on in which an indexed draw run (TryDrawIndexedRun) is looked for: those of the per-depth
    // window that still holds it, else those the command block of this depth already holds (a host that hands over
    // command blocks, such as the Metal host, has no shared windows), else none, and no run is looked for: a packet behind
    // a ring chunk advance, where the guest may still be appending, or one served by a one-off read. The block is never
    // filled here: the packet's own body is a view of that block's array, and a refill in place would hand the packet's
    // handler the words of another address.
    private ReadOnlySpan<uint> RunWords(int depth, in PacketCursor cursor, in PacketContext packet)
    {
        if (packet.Remaining < 10)
        {
            return default;
        }

        if (SharedPacketWindow(depth, packet.PacketAddress) is { } window)
        {
            if (!window.Holds(packet.PacketAddress, 10))
            {
                return default;
            }

            var start = window.IndexOf(packet.PacketAddress);
            return window.Words.AsSpan(start, (int)Math.Min(window.DwordCount - (uint)start, packet.Remaining));
        }

        return cursor.FollowedChunkAdvance
            ? default
            : HeldBlockWords(depth, packet.PacketAddress, packet.Remaining, 10, Math.Min(packet.Remaining, MaxIndexedRunDraws * 5));
    }

    private PacketWindow? ObtainPacketWindow(int depth, in PacketCursor cursor, ulong packetAddress)
    {
        if (cursor.FollowedChunkAdvance)
        {
            return null;
        }

        while (_packetWindowsByDepth.Count <= depth)
        {
            _packetWindowsByDepth.Add(new PacketWindow());
        }

        var window = _packetWindowsByDepth[depth];
        if (window.Covers(packetAddress, _packetWindowGeneration))
        {
            return window;
        }

        var toPageEnd = (uint)((PacketWindowPageBytes - (packetAddress & (PacketWindowPageBytes - 1))) / sizeof(uint));
        var dwords = Math.Min(Math.Min((uint)PacketWindow.CapacityDwords, cursor.Remaining), toPageEnd);
        if (dwords < 2)
        {
            return null;
        }

        window.Generation = -1;
        var words = window.Words.AsSpan(0, (int)dwords);
        RenderPhaseProfile.RecordCommandRead(RenderPhaseProfile.CommandReadKind.Header, words.Length * sizeof(uint));
        if (!TryReadCommand(packetAddress, MemoryMarshal.AsBytes(words), BufferEnd(cursor.Address, cursor.DwordCount)))
        {
            return null;
        }

        window.Address = packetAddress;
        window.DwordCount = dwords;
        window.Generation = _packetWindowGeneration;
        return window;
    }

    private static bool KeepsPacketWindows(uint header, ReadOnlySpan<uint> payload)
    {
        var opcode = PacketHeader.Opcode(header);
        if (opcode == PacketOpcode.Nop)
        {
            return PacketHeader.CustomCode(header) switch
            {
                PacketCustomCode.Zero => payload.IsEmpty || (payload[0] & 0xFFFF_0000u) != MarkerMagic || !MarkerHasSideEffect(payload[0] & 0xFFFu),
                PacketCustomCode.PushMarker or PacketCustomCode.PopMarker or PacketCustomCode.IndexCount or PacketCustomCode.DrawIndexAuto or
                    PacketCustomCode.ShaderRegisterTable or PacketCustomCode.ContextRegisterTable or PacketCustomCode.UserConfigRegisterTable => true,
                _ => false,
            };
        }

        return opcode is PacketOpcode.SetContextRegister or PacketOpcode.SetShaderRegister or PacketOpcode.SetUserConfigRegister or
            PacketOpcode.SetUserConfigRegisterIndex or PacketOpcode.SetContextRegisterIndirect or PacketOpcode.SetShaderRegisterIndirect or
            PacketOpcode.SetUserConfigRegisterIndirect or PacketOpcode.IndexBase or PacketOpcode.IndexBufferSize or PacketOpcode.IndexType or
            PacketOpcode.NumInstances or PacketOpcode.SetBase or PacketOpcode.DrawIndex2 or PacketOpcode.DrawIndexOffset2 or
            PacketOpcode.DrawIndexAuto or PacketOpcode.DrawIndexMultiAuto or PacketOpcode.DrawIndirect or PacketOpcode.DrawIndexIndirect or
            PacketOpcode.DrawIndirectMulti or PacketOpcode.DrawIndexIndirectMulti or PacketOpcode.DispatchDirect or
            PacketOpcode.DispatchIndirect or PacketOpcode.DispatchDrawPreamble;
    }

    // The payload lives in a per-depth scratch buffer for the handler call only.
    // How much of a packet is read in one go. Long packets (large register writes,
    // constant-RAM dumps) fall back to a second read for the rest of their body.
    private const uint PacketWindowDwords = 16;

    // The header and as much of the body as the window holds, in one guest read. A host that
    // hands over command blocks serves them (BlockWords); otherwise the per-depth window that
    // stays valid until a packet that may write memory (ObtainPacketWindow); otherwise one read
    // of PacketWindowDwords. Behind a ring chunk advance the guest may still be appending, so
    // the header is read alone and the body after it.
    private ReadOnlySpan<uint> ReadPacketWindow(int depth, in PacketCursor cursor, ulong packetAddress)
    {
        var remaining = cursor.Remaining;
        var dwords = cursor.FollowedChunkAdvance ? 1u : Math.Min(remaining, PacketWindowDwords);
        if (!cursor.FollowedChunkAdvance)
        {
            var blockWords = BlockWords(depth, packetAddress, remaining, dwords, dwords);
            if (!blockWords.IsEmpty)
            {
                return blockWords;
            }

            if (!UsePacketBlocks && ObtainPacketWindow(depth, in cursor, packetAddress) is { } shared)
            {
                var index = shared.IndexOf(packetAddress);
                return shared.Words.AsSpan(index, (int)shared.DwordCount - index);
            }
        }

        while (_payloadScratchByDepth.Count <= depth)
        {
            _payloadScratchByDepth.Add(new uint[PacketHeader.MaxLength]);
        }

        var scratch = _payloadScratchByDepth[depth].AsSpan(0, (int)dwords);
        RenderPhaseProfile.RecordCommandRead(
            RenderPhaseProfile.CommandReadKind.Header, scratch.Length * sizeof(uint));
        if (!_host.TryReadGuest(packetAddress, MemoryMarshal.AsBytes(scratch)))
        {
            throw _host.Fatal(
                $"The command stream cannot read a packet header: address=0x{packetAddress:X16} dwords={dwords}.");
        }

        return scratch;
    }

    // bufferEnd ends the packet's buffer, or is zero for a ring chunk the guest still appends to: the host may bring the
    // rest of the buffer in with this read (TryReadCommand).
    private ReadOnlySpan<uint> ReadPayload(int depth, ulong packetAddress, uint payloadDwords, uint remaining, ulong bufferEnd)
    {
        var blockWords = BlockWords(depth, packetAddress, remaining, payloadDwords + 1, payloadDwords + 1);
        if (!blockWords.IsEmpty)
        {
            return blockWords[1..];
        }

        while (_payloadScratchByDepth.Count <= depth)
        {
            _payloadScratchByDepth.Add(new uint[PacketHeader.MaxLength]);
        }

        var scratch = _payloadScratchByDepth[depth].AsSpan(0, (int)payloadDwords);
        if (payloadDwords != 0 && PacketProfile.Enabled)
        {
            PacketProfile.RecordPayloadRead(payloadDwords);
        }

        if (payloadDwords != 0)
        {
            RenderPhaseProfile.RecordCommandRead(RenderPhaseProfile.CommandReadKind.Payload, scratch.Length * sizeof(uint));
        }
        if (payloadDwords != 0 && !TryReadCommand(packetAddress + sizeof(uint), MemoryMarshal.AsBytes(scratch), bufferEnd))
        {
            throw _host.Fatal($"The command stream cannot read a packet: address=0x{packetAddress:X16} dwords={payloadDwords + 1}.");
        }

        return scratch;
    }

    private void DumpUnknownPacket(in PacketCursor cursor, uint offset)
    {
        var begin = offset > 8 ? offset - 8 : 0;
        var end = Math.Min(cursor.DwordCount, offset + 16);
        Console.Error.WriteLine($"[GPU][FATAL] The packet stream near the unknown packet: buffer=0x{cursor.Address:X16} dwords={cursor.DwordCount} offset=0x{offset:X5}");
        Span<byte> word = stackalloc byte[sizeof(uint)];
        for (var index = begin; index < end; index++)
        {
            var text = TryReadCommand(cursor.Address + ((ulong)index * sizeof(uint)), word)
                ? BinaryPrimitives.ReadUInt32LittleEndian(word).ToString("X8")
                : "????????";
            Console.Error.WriteLine($"\t{index:X5}{(index == offset ? ":" : " ")} {text}");
        }
    }

    // bufferEnd, when nonzero, ends the command buffer the read starts into: the host may bring the rest of it in with this
    // read (ICommandStreamHost.TryReadCommandSpan).
    private bool TryReadCommand(ulong address, Span<byte> destination, ulong bufferEnd = 0)
    {
        if (!_submittedCommands.IsEmpty && address >= _submittedCommandAddress)
        {
            var offset = address - _submittedCommandAddress;
            if (offset <= (ulong)_submittedCommands.Length && (ulong)destination.Length <= (ulong)_submittedCommands.Length - offset)
            {
                _submittedCommands.Span.Slice((int)offset, destination.Length).CopyTo(destination);
                return true;
            }
        }

        var span = CommandSpan(address, bufferEnd);
        return span > (ulong)destination.Length
            ? _host.TryReadCommandSpan(address, destination, span, operand: false)
            : _host.TryReadGuest(address, destination);
    }

    // A register table embedded in the root comes from the submit-time copy only when the copy was made for tables too.
    private bool TryReadTable(ulong address, Span<byte> destination) =>
        _submittedTablesFromCopy ? TryReadCommand(address, destination) : _host.TryReadGuest(address, destination);

    internal uint ReadDword(ulong address, RenderPhaseProfile.CommandReadKind readKind = RenderPhaseProfile.CommandReadKind.Operand32)
    {
        RenderPhaseProfile.RecordCommandRead(readKind, sizeof(uint));
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        // The packets themselves are command data; anything else is an operand earlier work may write.
        var read = readKind is RenderPhaseProfile.CommandReadKind.Header or RenderPhaseProfile.CommandReadKind.Payload
            ? TryReadCommand(address, bytes)
            : readKind == RenderPhaseProfile.CommandReadKind.RegisterTable
                ? TryReadTable(address, bytes)
                : _host.TryReadGuestOperand(address, bytes);
        if (!read)
        {
            throw GuestReadFatal(address, sizeof(uint));
        }

        return BinaryPrimitives.ReadUInt32LittleEndian(bytes);
    }

    internal ulong ReadQword(ulong address)
    {
        RenderPhaseProfile.RecordCommandRead(RenderPhaseProfile.CommandReadKind.Operand64, sizeof(ulong));
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        if (!_host.TryReadGuestOperand(address, bytes))
        {
            throw GuestReadFatal(address, sizeof(ulong));
        }

        return BinaryPrimitives.ReadUInt64LittleEndian(bytes);
    }

    /// <summary>
    /// Reads the bytes a wait packet polls, as they are in memory right now.
    /// </summary>
    /// <remarks>
    /// A poll is not an ordinary read: the hardware's command processor reads what memory
    /// holds and stalls on the value it finds, so waiting here for work that may be about
    /// to write those bytes only moves the stall onto the worker thread. An unmet compare
    /// suspends the submission instead, and the host wakes it when the write lands.
    /// </remarks>
    private ulong ReadWaitOperand(ulong address, bool is64Bit, bool commitPendingWrite) =>
        ReadWaitOperand(address, is64Bit, commitPendingWrite, allowStale: false, out _);

    // The first look at a wait: commits nothing, and may be answered from a host's relaxed copy (stale).
    private ulong ReadWaitOperand(ulong address, bool is64Bit, bool allowStale, out bool stale) =>
        ReadWaitOperand(address, is64Bit, commitPendingWrite: false, allowStale, out stale);

    private ulong ReadWaitOperand(ulong address, bool is64Bit, bool commitPendingWrite, bool allowStale, out bool stale)
    {
        RenderPhaseProfile.RecordCommandRead(is64Bit ? RenderPhaseProfile.CommandReadKind.Operand64 : RenderPhaseProfile.CommandReadKind.Operand32,
            is64Bit ? sizeof(ulong) : sizeof(uint));
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        var size = is64Bit ? sizeof(ulong) : sizeof(uint);
        stale = false;
        var read = commitPendingWrite || !allowStale
            ? _host.TryReadGuestWaitOperand(address, bytes[..size], commitPendingWrite)
            : _host.TryReadGuestWaitOperand(address, bytes[..size], allowStale: true, out stale);
        if (!read)
        {
            throw GuestReadFatal(address, (ulong)size);
        }

        return is64Bit ? BinaryPrimitives.ReadUInt64LittleEndian(bytes) : BinaryPrimitives.ReadUInt32LittleEndian(bytes);
    }

    /// <summary>
    /// Reads an operand earlier work on this queue may still be writing, or suspends the
    /// submission at this packet while that work finishes.
    /// </summary>
    /// <remarks>
    /// The command processor reads such an operand after the work ahead of it retires, and
    /// stalls in the meantime. Stalling the worker until the GPU drains holds every other
    /// queue behind this one, so the host commits the owing work and the submission parks on
    /// the bytes instead; the packet runs again, from its start, once they land. A host that
    /// cannot tell reads the bytes as they are now.
    /// </remarks>
    internal bool TryReadOperandOrSuspend(ulong address, Span<byte> destination)
    {
        // A label this queue recorded ahead of the packet is what the operand holds once the
        // work before it retires, which is when the command processor would read it.
        if (destination.Length is sizeof(uint) or sizeof(ulong) && PendingLabelLookup is { } pending &&
            pending(address, destination.Length == sizeof(ulong), out var labelValue))
        {
            NoteCausalRead();
            if (destination.Length == sizeof(ulong))
            {
                BinaryPrimitives.WriteUInt64LittleEndian(destination, labelValue);
            }
            else
            {
                BinaryPrimitives.WriteUInt32LittleEndian(destination, (uint)labelValue);
            }

            return true;
        }

        if (_host.CommitPendingOperandWrite(address, (ulong)destination.Length))
        {
            Interlocked.Increment(ref _operandSuspends);
            SuspendOn(CommandWaitCondition.Memory(address, (ulong)destination.Length));
            return false;
        }

        ReadBytes(address, destination);
        return true;
    }

    private static long _operandSuspends;

    /// <summary>Packets since startup that parked on an operand earlier work still owed instead of draining the GPU.</summary>
    public static long OperandSuspends => Interlocked.Read(ref _operandSuspends);

    internal void ReadBytes(ulong address, Span<byte> destination)
    {
        RenderPhaseProfile.RecordCommandRead(RenderPhaseProfile.CommandReadKind.Other, destination.Length);
        if (!_host.TryReadGuestOperand(address, destination))
        {
            throw GuestReadFatal(address, (ulong)destination.Length);
        }
    }

    private static long _skippedPacketTraceCount;

    // Skipped packets are silent otherwise; a skipped producer leaves its consumer with stale memory.
    internal void TraceSkippedPackets(string kind, ulong packetAddress, uint dwords, uint detail)
    {
        if (IndexedDrawTrace.Enabled)
            SkippedIndexedDrawScanner.Scan(_host.Memory.TryRead, packetAddress, dwords, IndexTypeAndSize, IndexBaseAddress,
                (count, type, address, packet) => IndexedDrawTrace.Write(
                    IndexedDrawTrace.Capture(count, type, address, _host.Memory.TryRead),
                    $"{kind}-candidate", SubmitId, packet), IndexedDrawTrace.ScanIssue);
        if (!ImageClearTrace.Enabled) return;
        _host.TraceGuestWrite($"command-skip-{kind}", packetAddress, (ulong)dwords * sizeof(uint));
        if (Interlocked.Increment(ref _skippedPacketTraceCount) > 256) return;
        var target = string.Empty;
        Span<byte> body = stackalloc byte[3 * sizeof(uint)];
        if (detail == PacketOpcode.IndirectBuffer && dwords == 4 && _host.TryReadGuest(packetAddress + sizeof(uint), body))
        {
            var words = MemoryMarshal.Cast<byte, uint>(body);
            var targetAddress = words[0] | ((ulong)(words[1] & 0xFFFFu) << 32);
            var targetDwords = words[2] & 0xFFFFFu;
            target = $" target=0x{targetAddress:X16} targetDwords={targetDwords} chain={(words[2] >> 20) & 1u}";
            TraceSkippedTargetPackets(targetAddress, targetDwords);
        }
        Console.Error.WriteLine($"[GPU][TRACE] CommandSkip kind={kind} packet=0x{packetAddress:X16} dwords={dwords} detail=0x{detail:X8}{target}");
    }

    private static readonly HashSet<ulong> _decodedSkipTargets = new();

    // Lists each packet of a skipped buffer once, so the skipped work can be identified.
    private void TraceSkippedTargetPackets(ulong address, uint dwords)
    {
        lock (_decodedSkipTargets)
        {
            if (_decodedSkipTargets.Count >= 16 || !_decodedSkipTargets.Add(address)) return;
        }
        var buffer = new byte[Math.Min(dwords, 4096u) * sizeof(uint)];
        if (buffer.Length == 0 || !_host.TryReadGuest(address, buffer)) return;
        var words = MemoryMarshal.Cast<byte, uint>(buffer);
        var packets = new List<string>();
        for (var offset = 0; offset < words.Length;)
        {
            var header = words[offset];
            if ((header >> 30) != 3)
            {
                packets.Add($"raw:0x{header:X8}");
                offset++;
                continue;
            }
            var length = (int)PacketHeader.Length(header);
            var marker = string.Empty;
            if (PacketHeader.Opcode(header) == PacketOpcode.Nop && PacketHeader.CustomCode(header) == PacketCustomCode.PushMarker &&
                offset + length <= words.Length)
            {
                var text = MemoryMarshal.AsBytes(words.Slice(offset + 1, length - 1));
                var end = text.IndexOf((byte)0);
                marker = $"\"{System.Text.Encoding.ASCII.GetString(end < 0 ? text : text[..end])}\"";
            }
            packets.Add($"0x{PacketHeader.Opcode(header):X2}/{length}{(PacketHeader.IsPredicated(header) ? "p" : "")}" +
                (PacketHeader.Opcode(header) == PacketOpcode.Nop ? $"[r=0x{PacketHeader.CustomCode(header):X2}]" : "") + marker);
            offset += Math.Max(length, 1);
        }
        Console.Error.WriteLine($"[GPU][TRACE] CommandSkipTarget target=0x{address:X16} dwords={dwords} packets={string.Join(',', packets)}");
    }

    internal void WriteDword(ulong address, uint value, string kind = "WRITE32", [CallerMemberName] string caller = "")
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        WriteBytes(address, bytes, kind, caller);
    }

    internal void WriteQword(ulong address, ulong value, string kind = "WRITE64", [CallerMemberName] string caller = "")
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        WriteBytes(address, bytes, kind, caller);
    }

    /// <summary>
    /// Told when this interpreter writes guest memory, so the queue can wake exactly
    /// the submissions whose compare reads those bytes. The queue sets it.
    /// </summary>
    internal Action<ulong, ulong>? GuestMemoryWritten { get; init; }

    /// <summary>Told when this interpreter defers a label to the GPU; the queue keeps it
    /// visible to other queues' waits until it lands.</summary>
    internal Action<ulong, int, ulong>? PendingLabelRecorded { get; init; }

    /// <summary>The same for a run of eight-byte labels of one value at a fixed stride, as one call.</summary>
    internal Action<ulong, int, ulong, ulong>? PendingQwordsRecorded { get; init; }

    internal PendingLabelReader? PendingLabelLookup { get; init; }

    internal delegate bool PendingLabelReader(ulong address, bool is64Bit, out ulong value);

    // The caller name labels the packet handler in the image-clear trace.
    internal void WriteBytes(ulong address, ReadOnlySpan<byte> source, string kind = "WRITE_BYTES", [CallerMemberName] string caller = "")
    {
        NotePacketBlockWrite();
        _host.IndirectArgumentWrites?.Invalidate(address, (ulong)source.Length);
        if (_host.TryDeferOrderedWrite(QueueId, address, source))
        {
            _lastWriteLength = 0;
            return;
        }

        if (!_host.TryWriteGuest(address, source, kind))
        {
            throw _host.Fatal($"The command stream cannot write guest memory: address=0x{address:X16} size={source.Length}.");
        }

        GuestMemoryWritten?.Invoke(address, (ulong)source.Length);
        if (CommandProcessorWriteHistory.Enabled && source.Length is sizeof(uint) or sizeof(ulong))
        {
            CommandProcessorWriteHistory.Record(QueueId, address, source.Length,
                source.Length == sizeof(uint)
                    ? BinaryPrimitives.ReadUInt32LittleEndian(source)
                    : BinaryPrimitives.ReadUInt64LittleEndian(source),
                kind, deferred: false);
        }

        _lastWriteLength = 0;
        if (source.Length is sizeof(uint) or sizeof(ulong))
        {
            _lastWriteAddress = address;
            _lastWriteValue = source.Length == sizeof(uint)
                ? BinaryPrimitives.ReadUInt32LittleEndian(source)
                : BinaryPrimitives.ReadUInt64LittleEndian(source);
            _lastWriteLength = source.Length;
            _lastWritePacket = _packetSerial;
            _lastWriteIsImmediate = null;
        }
        if (ImageClearTrace.Enabled) _host.TraceGuestWrite($"command-write-{caller}", address, (ulong)source.Length);
    }

    private static ulong Address(uint low, uint high) => low | ((ulong)high << 32);
}
