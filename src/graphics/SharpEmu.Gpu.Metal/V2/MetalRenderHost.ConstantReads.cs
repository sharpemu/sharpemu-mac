// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Globalization;
using System.Numerics;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// A guest records a dispatch's constants into its command buffer, from the other end of the memory its packets are in, and
// points the user data at them. The host reads them when it resolves the program. A program before it that binds an arena
// as writable, with that command memory somewhere inside, has a write record over them: the read waits for everything the
// GPU has queued, though the program stores to its own part of the arena.
//
// SHARPEMU_METAL_V2_CONSTANT_READS=audit still waits and says how often the wait was for anything: the bytes as they are when
// the read arrives, against the bytes once every write over them has landed. The first are what the dispatch would have been
// resolved with, so a store that reached memory before the read is no difference, and need be none.
//
// =1 reads them as they are, and the GPU checks them. A kernel in front of the dispatch, behind a barrier for everything
// before it, compares the words with memory, where every write recorded before the dispatch has landed by then. While its
// encoder is open and no such binding is written again, the dispatches behind it give it their words too: it reads its list
// when it runs, after the submission was committed. While an arena's write is pending every dispatch of a frame can be one
// of those, so a check of its own for each would cost more than the wait.
//
// A word that differs means the host resolved a dispatch with constants the guest never meant it to have. Every dispatch that
// gave the check its words then runs nothing: they take their group counts from slots the kernel zeroes. So does every later
// one of the same guest submission, which may build on what they left out. What they would have done is lost, and work of other
// submissions that needs it is not stopped. The host, told by a word it finds once the submission has completed, waits for
// those writers' stores from then on.
//
// To keep that from happening at all: a writer is trusted only after ConstantProofsNeeded waits behind it that changed
// nothing, so a program that does write constants is found while the host still waits. A program that stores by address is
// never read ahead for (what it leaves out may be a pointer something else stores through), nor one the host may carry out by
// itself from the constants it read, nor one before a dispatch of it was recorded (NoteConstantReader).
//
// The reads meant (ClassifyConstantRead) are those of a compute program's resolution, inside the block of memory its submission's
// own packets end in, behind those packets, with nothing pending over them but whole bindings (MetalGpuWriteRanges.
// TryListWholeBindings). A read of the command processor, a write with a range of its own (a copy, a fill, a label, a small
// buffer) and one without a known destination are not.
internal sealed partial class MetalRenderHost
{
    // The naturally aligned block taken for one command buffer's memory. A larger command buffer's constants can lie outside
    // the block its packets end in; those wait.
    private const int CommandBlockShift = 17;

    private const int ConstantAuditBytes = 1024;
    private const int MaxConstantChangeReports = 256;

    private enum ConstantRefusal { None, Reader, NoCommands, Elsewhere, OtherWrite, Count }

    internal const int ConstantReadsAheadMode = 1;

    // The words of one dispatch; past this many it waits.
    private const int MaxConstantsAhead = 256;
    // Of one check, and the checks in flight.
    private const int ConstantCheckWords = 4096;
    private const int ConstantCheckDispatches = 1024;
    private const int ConstantCheckSlots = 1024;
    private const int ConstantCheckHeaderBytes = 32;
    private const int ConstantCheckThreads = 64;
    private const uint ConstantsFinal = 1;
    private const uint ConstantsSkipped = 2;

    private const string ConstantCheckFunction = "sharpemu_check_constants";
    private const string ConstantCheckSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct sharpemu_constant
        {
            device const uint* memory;
            uint expected;
            uint pad;
        };

        struct sharpemu_checked_dispatch
        {
            device uint* groups;
        };

        struct sharpemu_constant_check
        {
            device const sharpemu_constant* constants;
            device const sharpemu_checked_dispatch* dispatches;
            uint constant_count;
            uint dispatch_count;
            uint result;
            uint submission;
        };

        kernel void sharpemu_check_constants(device const sharpemu_constant_check& check [[buffer(0)]],
                                             device atomic_uint* results [[buffer(1)]],
                                             uint lane [[thread_position_in_threadgroup]],
                                             uint lanes [[threads_per_threadgroup]])
        {
            threadgroup atomic_uint wrong;
            if (lane == 0u)
            {
                atomic_store_explicit(&wrong, 0xFFFFFFFFu, memory_order_relaxed);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = lane; index < check.constant_count; index += lanes)
            {
                if (*check.constants[index].memory != check.constants[index].expected)
                {
                    atomic_fetch_min_explicit(&wrong, index, memory_order_relaxed);
                    break;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint first = atomic_load_explicit(&wrong, memory_order_relaxed);
            const bool skipped = atomic_load_explicit(&results[check.submission], memory_order_relaxed) != 0u;
            if (first != 0xFFFFFFFFu || skipped)
            {
                for (uint index = lane; index < check.dispatch_count; index += lanes)
                {
                    device uint* groups = check.dispatches[index].groups;
                    groups[0] = 0u;
                    groups[1] = 0u;
                    groups[2] = 0u;
                }
            }

            threadgroup_barrier(mem_flags::mem_device);
            if (lane == 0u)
            {
                if (first != 0xFFFFFFFFu)
                {
                    atomic_store_explicit(&results[check.submission], 1u, memory_order_relaxed);
                }

                atomic_store_explicit(&results[check.result], first != 0xFFFFFFFFu ? first + 3u : skipped ? 2u : 1u, memory_order_relaxed);
            }
        }
        """;

    // One encoded check and what was given to it so far.
    private sealed unsafe class ConstantCheck
    {
        private readonly byte* _contents;
        private readonly ulong _address;

        public ConstantCheck(Span<byte> contents, ulong address, int result, int submissionFlag)
        {
            _contents = (byte*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(contents));
            _address = address;
            Result = result;
            ((ulong*)_contents)[0] = address + ConstantCheckHeaderBytes;
            ((ulong*)_contents)[1] = address + ConstantCheckHeaderBytes + (ConstantCheckWords * 16);
            ((uint*)_contents)[4] = 0;
            ((uint*)_contents)[5] = 0;
            ((uint*)_contents)[6] = (uint)result;
            ((uint*)_contents)[7] = (uint)submissionFlag;
        }

        public const ulong Bytes = ConstantCheckHeaderBytes + (ConstantCheckWords * 16) + (ConstantCheckDispatches * sizeof(ulong));

        public int Result { get; }

        public ulong Serial { get; init; }

        public long Encoder { get; init; }

        // Every write recorded up to this one is in front of the check (MetalGpuWriteRanges.LastSequence).
        public ulong Sequence { get; init; }

        public (int Queue, ulong Submission) Submission { get; init; }

        public List<(ulong Address, uint Word, ulong Reader)> Constants { get; } = [];

        public HashSet<ulong> Writers { get; } = [];

        public int Dispatches { get; private set; }

        public bool Takes(int words) => Constants.Count + words <= ConstantCheckWords && Dispatches < ConstantCheckDispatches;

        // gpuAddress 0: the constant cannot be read there any more. The entry then compares its own last word, and fails.
        public void AddConstant(ulong address, uint word, ulong reader, ulong gpuAddress)
        {
            var offset = ConstantCheckHeaderBytes + (Constants.Count * 16);
            var entry = _contents + offset;
            *(ulong*)entry = gpuAddress != 0 ? gpuAddress : _address + (ulong)offset + 12;
            ((uint*)entry)[2] = gpuAddress != 0 ? word : 1;
            ((uint*)entry)[3] = 0;
            Constants.Add((address, word, reader));
            ((uint*)_contents)[4] = (uint)Constants.Count;
        }

        public void AddDispatch(ulong groups)
        {
            ((ulong*)(_contents + ConstantCheckHeaderBytes + (ConstantCheckWords * 16)))[Dispatches++] = groups;
            ((uint*)_contents)[5] = (uint)Dispatches;
        }
    }

    /// <summary>The waits behind a writer that have to change nothing before constants are read ahead of it. Tests set it.</summary>
    internal int ConstantProofsNeeded { get; set; } = 8;

    private readonly List<(ulong Address, uint Word)> _constantsAhead = [];
    private readonly HashSet<ulong> _constantWritersAhead = [];
    private ulong _constantReaderAhead;
    private ulong _constantSequenceAhead;
    private ulong _resolutionSequence;
    // The thread a dispatch is being resolved on, to be recorded at once; 0 outside of that. Reads of other threads are not its.
    private int _dispatchResolver;
    // The part of the running submission's command memory _constantWriters stands for, with what it was listed from: while
    // none of that changes, every constant in it has the same answer, for this dispatch and the ones behind it. All of what
    // lies behind the packets, or where another write is pending in there, the one line of a read.
    private readonly record struct ConstantRegion(ulong Start, ulong End, long Writes, long ImageSet, long GpuModified, ulong Serial, ulong Sequence);

    private const ulong ConstantLineBytes = 256;
    private ConstantRegion _constantRegion;
    // Programs a dispatch of which was recorded; writers by the waits behind them that changed nothing; and those that did
    // store into constants.
    private readonly HashSet<ulong> _constantReaders = [];
    private readonly Dictionary<ulong, int> _constantWriterProofs = [];
    private readonly HashSet<ulong> _constantWritersRefused = [];
    private readonly Queue<ConstantCheck> _constantChecks = new();
    private ConstantCheck? _openConstantCheck;
    // The guest submission whose dispatches stop with a wrong guess, and its flag.
    private (int Queue, ulong Submission) _checkedSubmission = (-1, 0);
    private int _checkedSubmissionFlag;
    private int _checkedSubmissionNext;
    private nint _constantCheckPipeline;
    private nint _constantCheckResults;
    private nint _constantCheckResultsContents;
    private int _constantCheckNext;
    private long _constantWordsAhead, _constantDispatchesAhead, _constantDispatchesGated, _constantChecksMade, _constantChecksPassed, _constantChecksLost,
        _constantChecksSkipped, _constantAheadDropped;
    private long _constantAheadUnlearned, _constantAheadUnproven, _constantAheadRefused, _constantAheadFull;

    /// <summary>Tests: the checks made on the GPU that passed, that found a wrong guess, and that only stopped what follows one.</summary>
    internal (long Passed, long Wrong, long Skipped) ConstantChecks { get; private set; }

    /// <summary>Tests: how often a host read waited for a recorded write.</summary>
    internal long ReadRangeWaits => _waitsByReason[(int)MetalWaitReason.ReadRange];

    public bool ReadsConstantsAhead => _constantsAhead.Count != 0;

    public void BeginDispatchResolution()
    {
        _dispatchResolver = Environment.CurrentManagedThreadId;
        // Everything recorded so far is in front of a check this dispatch makes; what it writes itself is noted later.
        _resolutionSequence = _gpuWrites.LastSequence;
        ForgetConstantsAhead();
        if (_constantRegion.End != 0 && _constantRegion.Serial <= CompletedSerial)
        {
            // Nothing is pending over it any more: its constants are plain memory again.
            _constantRegion = default;
        }

        if (_constantChecks.Count != 0)
        {
            TakeConstantChecks();
        }
    }

    public void EndDispatchResolution()
    {
        _dispatchResolver = 0;
        if (_constantsAhead.Count != 0)
        {
            // Resolved and not recorded.
            _constantAheadDropped++;
            ForgetConstantsAhead();
        }
    }

    private void ForgetConstantsAhead()
    {
        _constantsAhead.Clear();
        _constantWritersAhead.Clear();
        _constantReaderAhead = 0;
        _constantSequenceAhead = 0;
    }

    // A dispatch of the program is recorded: the next one may be resolved without a wait. A program that only stores one value
    // everywhere is one the host may carry out as a metadata clear; run as a dispatch it does the same (RenderRecorder offers
    // the host nothing while ReadsConstantsAhead).
    internal void NoteConstantReader(ShaderProgramInfo program)
    {
        if (LiveSwitches.ConstantReads.Value != ConstantReadsAheadMode || program.Hash == 0 || _constantReaders.Contains(program.Hash) ||
            program.WritesDeviceAddresses || program.MayRunOnHost() || program.Bindings?.Find(DescriptorBindingKind.LocalDataShareSpill) is not null)
        {
            return;
        }

        _constantReaders.Add(program.Hash);
    }

    /// <summary>Tests: whether constants may be read ahead for dispatches of the program.</summary>
    internal bool IsConstantReader(ulong hash) => _constantReaders.Contains(hash);

    // What the waits that reads ahead stand for would have waited for: every write of a submission up to this one, recorded up
    // to this order. A data word the GPU may still write is learned as one the shader loads itself, for good
    // (IsDataWordPending, DeviceDataLoads), which plans and compiles its program again. The planner reads the pointer to such
    // a word first: that read used to wait, and nothing was pending behind it. Answered ahead it leaves the writes pending, and
    // programs that never learned a word before learned all of theirs. So the probe is told what the wait would have left.
    // The order is raised first and read last: with a serial seen, its order is.
    private ulong _constantsAwaitedSerial, _constantsAwaitedSequence;

    /// <summary>Tests: false leaves what is pending behind a read ahead to teach, as before the rule.</summary>
    internal bool ReadsAheadCountAsWaits { get; set; } = true;

    /// <summary>Tests: called before (false) and after (true) constants are read ahead, on the thread that resolves.</summary>
    internal Action<bool>? ConstantsReadAheadHook { get; set; }

    private void NoteAwaited(ulong serial, ulong sequence)
    {
        Raise(ref _constantsAwaitedSequence, sequence);
        Raise(ref _constantsAwaitedSerial, serial);

        static void Raise(ref ulong value, ulong to)
        {
            var seen = Volatile.Read(ref value);
            while (seen < to && Interlocked.CompareExchange(ref value, to, seen) is var found && found != seen)
            {
                seen = found;
            }
        }
    }

    // Whether the newest pending write over a word is one a read ahead stands for the wait on. Any thread; the worker asks the
    // records themselves, another one a snapshot (unknown counts as pending, as in the probe).
    private bool IsAwaitedWrite(ulong address, ulong serial, bool worker)
    {
        if (!ReadsAheadCountAsWaits || serial > Volatile.Read(ref _constantsAwaitedSerial))
        {
            return false;
        }

        var awaited = Volatile.Read(ref _constantsAwaitedSequence);
        return worker ? _gpuWrites.LatestSequence(address, sizeof(uint), HostRead) <= awaited
            : _gpuWrites.TryLatestSequenceSnapshot(address, sizeof(uint), out var latest, HostRead) && latest <= awaited;
    }

    // The constants as they are in memory, for the check in front of the dispatch being resolved. False: wait for them.
    private bool TryReadConstantsAhead(ulong address, Span<byte> destination)
    {
        var size = (ulong)destination.Length;
        if (_dispatchResolver != Environment.CurrentManagedThreadId || ((address | size) & 3) != 0 ||
            // Bytes the command processor still has to write are not in memory yet, and are when the check runs.
            (_cpOverlay.Count != 0 && OverlayCoverageHinted(address, size) != MetalOverlayCoverage.None))
        {
            return false;
        }

        if ((!IsConstantRegionCurrent() || address < _constantRegion.Start || address + size > _constantRegion.End) && !TryEnterConstantRegion(address, size))
        {
            return false;
        }

        var reader = SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash;
        if (!_constantReaders.Contains(reader) || (_constantReaderAhead != 0 && _constantReaderAhead != reader))
        {
            _constantAheadUnlearned++;
            return false;
        }

        foreach (var write in _constantWriters)
        {
            if (_constantWritersRefused.Contains(write.Writer))
            {
                _constantAheadRefused++;
                return false;
            }

            if (_constantWriterProofs.GetValueOrDefault(write.Writer) < ConstantProofsNeeded)
            {
                _constantAheadUnproven++;
                return false;
            }
        }

        if (_constantsAhead.Count + (destination.Length / sizeof(uint)) > MaxConstantsAhead || _constantChecks.Count >= ConstantCheckSlots - 1)
        {
            _constantAheadFull++;
            return false;
        }

        ConstantsReadAheadHook?.Invoke(false);
        if (!_memory.TryRead(address, destination))
        {
            return false;
        }

        // The bytes the resolution gets are the ones checked: memory may change right behind this read.
        for (var at = 0; at < destination.Length; at += sizeof(uint))
        {
            var constant = (address + (ulong)at, BitConverter.ToUInt32(destination[at..]));
            if (!_constantsAhead.Contains(constant))
            {
                _constantsAhead.Add(constant);
            }
        }

        foreach (var write in _constantWriters)
        {
            _constantWritersAhead.Add(write.Writer);
        }

        _constantSequenceAhead = Math.Max(_constantSequenceAhead, _constantRegion.Sequence);
        _constantReaderAhead = reader;
        NoteAwaited(_constantRegion.Serial, _gpuWrites.LastSequence);
        ConstantsReadAheadHook?.Invoke(true);
        _constantWordsAhead += destination.Length / sizeof(uint);
        return true;
    }

    private bool IsConstantRegionCurrent() =>
        _constantRegion.End != 0 && _constantRegion.Writes == _gpuWrites.WatchStamp && _constantRegion.ImageSet == _imageCache.ImageSetVersion &&
        _constantRegion.GpuModified == _imageCache.Epochs.GpuModified;

    // Lists the writers over the constants of the running submission, or over the line of this one. False: they are to be
    // waited for, or there is nothing to wait for.
    private bool TryEnterConstantRegion(ulong address, ulong size)
    {
        _constantRegion = default;
        if (PendingSerialHinted(address, size, HostRead) == 0)
        {
            return false;
        }

        if (_sliceCommands.End != 0 && IsInCommandMemory(_sliceCommands, address, size) &&
            Enter(_sliceCommands.End, ((address >> CommandBlockShift) + 1) << CommandBlockShift))
        {
            return true;
        }

        var line = address & ~(ConstantLineBytes - 1);
        return address + size <= line + ConstantLineBytes && line >= _sliceCommands.End && Enter(line, line + ConstantLineBytes);

        bool Enter(ulong start, ulong end)
        {
            if (_imageCache.HasGpuModifiedImageBytes(start, end - start) || _imageCache.HasStaleHtile(start, end - start) ||
                ClassifyConstantRead(start, end - start) != ConstantRefusal.None)
            {
                return false;
            }

            _gpuWrites.Watch(start, end);
            _constantRegion = new ConstantRegion(
                start, end, _gpuWrites.WatchStamp, _imageCache.ImageSetVersion, _imageCache.Epochs.GpuModified,
                _gpuWrites.ListedSerial, _gpuWrites.ListedSequence);
            return true;
        }
    }

    // Whether the dispatch being recorded takes its counts from a slot a check can zero: it was resolved ahead, or follows one
    // that was in its guest submission, whose check has yet to answer.
    private bool ChecksThisDispatch =>
        _constantsAhead.Count != 0 || (_constantChecks.Count != 0 && _checkedSubmission == (_streamQueue, _streamSubmission));

    // For a dispatch with counts of its own: the slot it takes them from. Not valid when there is nothing to check.
    private MetalGuestRange CheckDispatch(nint encoder, uint groupsX, uint groupsY, uint groupsZ)
    {
        if (!ChecksThisDispatch)
        {
            return default;
        }

        var groups = _guestMemory.Allocate(4 * sizeof(uint), 16, out var contents);
        BitConverter.TryWriteBytes(contents, groupsX);
        BitConverter.TryWriteBytes(contents[4..], groupsY);
        BitConverter.TryWriteBytes(contents[8..], groupsZ);
        BitConverter.TryWriteBytes(contents[12..], 0u);
        CheckDispatch(encoder, in groups, joins: true);
        return groups;
    }

    // For a dispatch whose slot the GPU writes: behind that write, so it needs a check of its own.
    private void CheckGuardedDispatch(nint encoder, in MetalGuestRange groups)
    {
        if (ChecksThisDispatch)
        {
            CheckDispatch(encoder, in groups, joins: false);
        }
    }

    private void CheckDispatch(nint encoder, in MetalGuestRange groups, bool joins)
    {
        var submission = (_streamQueue, _streamSubmission);
        // The late words are read by the GPU once the submission is committed, in every encoder that reads late guard records.
        if (_openConstantCheck is not { } check || !joins || !GuardReadsLateRecords || check.Encoder != _encoderEpoch || check.Serial != SubmissionSerial ||
            check.Submission != submission || _constantSequenceAhead > check.Sequence || !check.Takes(_constantsAhead.Count))
        {
            check = EncodeConstantCheck(encoder, submission);
        }

        var page = ulong.MaxValue;
        var toGpu = 0ul;
        foreach (var (address, word) in _constantsAhead)
        {
            if (address >> 12 != page)
            {
                var range = _guestMemory.Resolve(address, sizeof(uint));
                page = address >> 12;
                toGpu = range.IsValid ? range.GpuAddress - address : 0;
            }

            check.AddConstant(address, word, _constantReaderAhead, toGpu == 0 ? 0 : address + toGpu);
        }

        check.Writers.UnionWith(_constantWritersAhead);
        check.AddDispatch(groups.GpuAddress);
        _constantDispatchesGated++;
        _constantDispatchesAhead += _constantsAhead.Count != 0 ? 1 : 0;
        ForgetConstantsAhead();
    }

    private ConstantCheck EncodeConstantCheck(nint encoder, (int Queue, ulong Submission) submission)
    {
        if (_constantCheckPipeline == 0)
        {
            _constantCheckPipeline = BuildGuardPipeline(ConstantCheckSource, ConstantCheckFunction, render: false);
            // The checks' results, then the submissions' flags.
            _constantCheckResults = _guestMemory.CreateResidentSharedBuffer(
                2 * ConstantCheckSlots * sizeof(uint), "compute.constant-checks", out _constantCheckResultsContents, out _);
        }

        if (_checkedSubmission != submission)
        {
            _checkedSubmission = submission;
            _checkedSubmissionFlag = ConstantCheckSlots + _checkedSubmissionNext;
            _checkedSubmissionNext = (_checkedSubmissionNext + 1) % ConstantCheckSlots;
            Volatile.Write(ref ConstantCheckResult(_checkedSubmissionFlag), 0u);
        }

        var result = _constantCheckNext;
        _constantCheckNext = (result + 1) % ConstantCheckSlots;
        Volatile.Write(ref ConstantCheckResult(result), 0u);
        var list = _guestMemory.Allocate(ConstantCheck.Bytes, 16, out var contents);
        var check = new ConstantCheck(contents, list.GpuAddress, result, _checkedSubmissionFlag)
        {
            Serial = SubmissionSerial, Encoder = _encoderEpoch, Sequence = _resolutionSequence, Submission = submission,
        };
        NameSubmissionResidents(encoder, stages: 0, ResidentMarkCompute);
        BeginWordTransfer(encoder, _constantCheckPipeline);
        MetalNative.SendSetBuffer(encoder, SelOcclusionBuffer, list.Buffer, (nuint)list.Offset, 0);
        MetalNative.SendSetBuffer(encoder, SelOcclusionBuffer, _constantCheckResults, 0, 1);
        MetalNative.SendDispatch(encoder, SelOcclusionDispatch,
            new MtlSize { Width = 1, Height = 1, Depth = 1 }, new MtlSize { Width = ConstantCheckThreads, Height = 1, Depth = 1 });
        EndWordTransfer(encoder);
        _constantChecks.Enqueue(check);
        _openConstantCheck = check;
        _constantChecksMade++;
        return check;
    }

    private unsafe ref uint ConstantCheckResult(int slot) => ref ((uint*)_constantCheckResultsContents)[slot];

    // The checks of completed submissions. A writer that stored into constants read ahead of it is waited for from now on.
    internal void TakeConstantChecks()
    {
        var completed = CompletedSerial;
        while (_constantChecks.TryPeek(out var check) && check.Serial <= completed)
        {
            _constantChecks.Dequeue();
            if (ReferenceEquals(check, _openConstantCheck))
            {
                _openConstantCheck = null;
            }

            var result = Volatile.Read(ref ConstantCheckResult(check.Result));
            if (result == ConstantsFinal)
            {
                _constantChecksPassed++;
                ConstantChecks = ConstantChecks with { Passed = ConstantChecks.Passed + 1 };
                continue;
            }

            if (result == ConstantsSkipped)
            {
                _constantChecksSkipped++;
                ConstantChecks = ConstantChecks with { Skipped = ConstantChecks.Skipped + 1 };
                continue;
            }

            _constantWritersRefused.UnionWith(check.Writers);
            if (result == 0)
            {
                // The submission failed before the check ran, and its dispatches with it.
                _constantChecksLost++;
                continue;
            }

            ConstantChecks = ConstantChecks with { Wrong = ConstantChecks.Wrong + 1 };
            if (_constantChangeReports++ < MaxConstantChangeReports)
            {
                var (address, word, reader) = check.Constants[(int)result - 3];
                Span<byte> now = stackalloc byte[sizeof(uint)];
                _ = _memory.TryRead(address, now);
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"[METAL-V2][CONSTANT-READ] wrong guess: {check.Dispatches} dispatches and the rest of their submission ran nothing, the writers are waited for from now on: ") +
                    string.Create(CultureInfo.InvariantCulture,
                    $"address=0x{address:X16} reader=0x{reader:X16} writers=[{string.Join(',', check.Writers.Select(static writer => $"0x{writer:X16}"))}] ") +
                    $"used=0x{word:X8} now=0x{BitConverter.ToUInt32(now):X8} queue={check.Submission.Queue} submission={check.Submission.Submission} serial={check.Serial}");
            }
        }
    }

    // The packets of the submissions the stream has begun, for the worker, which may be behind it.
    private readonly ConcurrentDictionary<(int Queue, ulong Submission), (ulong Address, uint DwordCount)> _commandMemory = new();
    private long _commandMemoryNotes;
    private (ulong Start, ulong End) _sliceCommands;

    private readonly List<(ulong Writer, ulong Bytes, ulong Serial)> _constantWriters = [];
    private readonly byte[] _constantsBefore = new byte[ConstantAuditBytes];
    private readonly byte[] _constantsAfter = new byte[ConstantAuditBytes];
    private (ulong Start, int Bytes) _constantsKept;
    private bool _constantsElsewhere;

    // The last wait of a reader that is no program's resolution, for the report: on the way of a dispatch that was read ahead
    // for, it waits for what that did not.
    private (ulong Address, ulong Size, ulong Reader, string? Stage, bool LineFill, bool InDispatch, int Queue) _constantNotMeant;
    // The last read about to wait, for SHARPEMU_METAL_V2_WAIT_ORIGINS.
    private string _constantRefusal = "off";
    private readonly long[] _constantRefusals = new long[(int)ConstantRefusal.Count];
    private readonly Dictionary<int, (long Reads, long Changed)> _constantsBySize = [];
    private readonly Dictionary<(ulong Writer, ulong Reader), (long Reads, long Changed)> _constantsByPair = [];
    private long _constantReads, _constantReadsChanged, _constantReadsNearby;
    private long _constantReadsElsewhere, _constantReadsElsewhereChanged;
    private int _constantChangeReports;

    /// <summary>The guest ring the worker's slice belongs to, for the wait lines.</summary>
    private string StreamRingName => _streamQueue switch { < 0 => "none", 0 => "graphics", _ => "compute" };

    /// <summary>Tests: the audited reads, and those whose wait changed the bytes.</summary>
    internal (long Reads, long Changed) ConstantReadAudit { get; private set; }

    // The thread that runs the slice, before the slice's first item goes to the worker.
    private void NoteCommandMemory(int queueId, ulong submissionId)
    {
        if (++_commandMemoryNotes % 8192 == 0)
        {
            // Every submission in flight at once is far fewer; one forgotten only makes its reads wait.
            _commandMemory.Clear();
        }

        _commandMemory[(queueId, submissionId)] = CommandStream.RunningCommands;
    }

    // Worker: a slice of this submission begins.
    private void EnterCommandMemory(int queueId, ulong submissionId)
    {
        _sliceCommands = _commandMemory.TryGetValue((queueId, submissionId), out var commands) && commands.Address != 0 && commands.DwordCount != 0
            ? (commands.Address, commands.Address + ((ulong)commands.DwordCount * sizeof(uint)))
            : default;
        _constantRegion = default;
        _gpuWrites.KeepsWholeBindingsApart = LiveSwitches.ConstantReads.Value != 0 || LiveSwitches.CommandsApart.Value != 0 ||
            LiveSwitches.ConstantsApart.Value != 0;
        _gpuWrites.KeepsConstantsApart = LiveSwitches.ConstantsApart.Value is ConstantsApartOfDraws or ConstantsApartOfAll;
        _gpuWrites.KeepsCommandsApart = LiveSwitches.CommandsApart.Value == 1;
        if (queueId != 0 && _sliceCommands.End != 0 && LiveSwitches.ConstantReads.Value == ConstantReadsAheadMode &&
            PendingSerialHinted(_sliceCommands.Start, _sliceCommands.End - _sliceCommands.Start, MetalHostRead.Commands) is var pending and not 0)
        {
            // A compute submission's packets come from their copy (SubmitCapture.CopiesCompute). Reading them from memory
            // waited here, and what that left for the planner's question about pending words is kept (IsAwaitedWrite).
            NoteAwaited(pending, _gpuWrites.LastSequence);
        }
    }

    // Behind the packets of the running submission, in the block they end in.
    private static bool IsInCommandMemory((ulong Start, ulong End) commands, ulong address, ulong size) =>
        commands.End != 0 && size != 0 && address >= commands.End && address <= ulong.MaxValue - size &&
        (address + size - 1) >> CommandBlockShift == (commands.End - 1) >> CommandBlockShift;

    // A read about to wait for a recorded write: whether it is one of the constant reads above. Elsewhere: it would be, but for
    // where it reads.
    private ConstantRefusal ClassifyConstantRead(ulong address, ulong size)
    {
        if (SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash == 0 || GuestReadContext.ShaderStage != "Compute" || GuestReadContext.LineFill)
        {
            return ConstantRefusal.Reader;
        }

        if (_sliceCommands.End == 0)
        {
            return ConstantRefusal.NoCommands;
        }

        if (_cpOverlay.Count != 0 && OverlayCoverageHinted(address, size) != MetalOverlayCoverage.None)
        {
            _gpuWrites.ListRefusedBy = "Owed";
            return ConstantRefusal.OtherWrite;
        }

        if (!_gpuWrites.TryListWholeBindings(address, size, CompletedSerial, _constantWriters))
        {
            return ConstantRefusal.OtherWrite;
        }

        return IsInCommandMemory(_sliceCommands, address, size) ? ConstantRefusal.None : ConstantRefusal.Elsewhere;
    }

    // Keeps the bytes a read finds, with those around it: the dispatch's other constants. True when the read is to be compared
    // after its wait.
    private bool BeginConstantReadAudit(ulong address, ulong size)
    {
        // The writers are listed for this read now.
        _constantRegion = default;
        // With =1 the waits that are left: those behind a writer not trusted yet are what it comes to be trusted by.
        _constantRefusal = "off";
        if (LiveSwitches.ConstantReads.Value == 0)
        {
            return false;
        }

        var refusal = ClassifyConstantRead(address, size);
        _constantRefusals[(int)refusal]++;
        _constantRefusal = refusal == ConstantRefusal.OtherWrite ? $"behind:{_gpuWrites.ListRefusedBy}" : refusal.ToString();
        if (refusal is ConstantRefusal.Reader or ConstantRefusal.NoCommands)
        {
            _constantNotMeant = (address, size, SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash, GuestReadContext.ShaderStage, GuestReadContext.LineFill,
                _dispatchResolver != 0, _streamQueue);
        }

        if (refusal is not (ConstantRefusal.None or ConstantRefusal.Elsewhere) || size > ConstantAuditBytes / 2)
        {
            return false;
        }

        _constantsElsewhere = refusal == ConstantRefusal.Elsewhere;
        var start = address & ~255ul;
        var bytes = ConstantAuditBytes;
        if (!_constantsElsewhere)
        {
            start = Math.Max(start, _sliceCommands.End);
            bytes = (int)Math.Min((ulong)bytes, (((address >> CommandBlockShift) + 1) << CommandBlockShift) - start);
        }

        if (!_memory.TryRead(start, _constantsBefore.AsSpan(0, bytes)))
        {
            // The bytes around it are not all there: the read alone.
            (start, bytes) = (address, (int)size);
            if (!_memory.TryRead(start, _constantsBefore.AsSpan(0, bytes)))
            {
                return false;
            }
        }

        _constantsKept = (start, bytes);
        return true;
    }

    // The wait is over: every write listed over the bytes has landed.
    private void AuditConstantRead(ulong address, ulong size)
    {
        var (start, bytes) = _constantsKept;
        var before = _constantsBefore.AsSpan(0, bytes);
        var after = _constantsAfter.AsSpan(0, bytes);
        if (!_memory.TryRead(start, after))
        {
            return;
        }

        var at = (int)(address - start);
        var changed = !before.Slice(at, (int)size).SequenceEqual(after.Slice(at, (int)size));
        if (_constantsElsewhere)
        {
            _constantReadsElsewhere++;
            _constantReadsElsewhereChanged += changed ? 1 : 0;
            return;
        }

        _constantReads++;
        _constantReadsChanged += changed ? 1 : 0;
        ConstantReadAudit = (ConstantReadAudit.Reads + 1, ConstantReadAudit.Changed + (changed ? 1 : 0));
        _constantReadsNearby += !changed && !before.SequenceEqual(after) ? 1 : 0;
        var reader = SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash;
        var widest = 0ul;
        foreach (var write in _constantWriters)
        {
            widest = Math.Max(widest, write.Bytes);
            Count(_constantsByPair, (write.Writer, reader), changed);
            if (changed)
            {
                _constantWritersRefused.Add(write.Writer);
            }
            else
            {
                var proofs = _constantWriterProofs.GetValueOrDefault(write.Writer) + 1;
                _constantWriterProofs[write.Writer] = proofs;
                if (proofs == ConstantProofsNeeded)
                {
                }
            }
        }

        Count(_constantsBySize, 63 - BitOperations.LeadingZeroCount(widest), changed);
        if (changed && _constantChangeReports < MaxConstantChangeReports)
        {
            _constantChangeReports++;
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[METAL-V2][CONSTANT-READ] changed address=0x{address:X16} size=0x{size:X} reader=0x{reader:X16} ") +
                $"writers=[{string.Join(',', _constantWriters.Select(static write => $"0x{write.Writer:X16}:0x{write.Bytes:X}@{write.Serial}"))}] " +
                $"ring={StreamRingName} queue={_streamQueue} commands=0x{_sliceCommands.Start:X16}..0x{_sliceCommands.End:X16} " +
                $"before={Convert.ToHexString(before.Slice(at, (int)Math.Min(size, 32)))} after={Convert.ToHexString(after.Slice(at, (int)Math.Min(size, 32)))}");
        }

        static void Count<T>(Dictionary<T, (long Reads, long Changed)> counts, T key, bool changed) where T : notnull
        {
            var current = counts.GetValueOrDefault(key);
            counts[key] = (current.Reads + 1, current.Changed + (changed ? 1 : 0));
        }
    }

    // One line with every report window in which a read was looked at. Pairs and sizes are reads/changed.
    private void PrintConstantReads()
    {
        if (_constantChecks.Count != 0)
        {
            TakeConstantChecks();
        }

        if (LiveSwitches.ConstantReads.Value == 0 && Array.TrueForAll(_constantRefusals, static count => count == 0))
        {
            return;
        }

        Console.Error.WriteLine(DescribeConstantReads());
        Array.Clear(_constantRefusals);
        _constantsBySize.Clear();
        _constantsByPair.Clear();
        _constantReads = _constantReadsChanged = _constantReadsNearby = 0;
        _constantReadsElsewhere = _constantReadsElsewhereChanged = 0;
        _constantWordsAhead = _constantDispatchesAhead = _constantDispatchesGated = _constantChecksMade = _constantChecksPassed = 0;
        _constantChecksLost = _constantChecksSkipped = _constantAheadDropped = 0;
        _constantAheadUnlearned = _constantAheadUnproven = _constantAheadRefused = _constantAheadFull = 0;
    }

    internal string DescribeConstantReads() =>
        $"[METAL-V2][CONSTANT-READS] mode={LiveSwitches.ConstantReads.Text} reads={_constantReads} changed={_constantReadsChanged} " +
            $"changed_nearby={_constantReadsNearby} elsewhere={_constantReadsElsewhere}/{_constantReadsElsewhereChanged} " +
            $"not_meant=[reader:{_constantRefusals[(int)ConstantRefusal.Reader]},no_commands:{_constantRefusals[(int)ConstantRefusal.NoCommands]}," +
            $"other_write:{_constantRefusals[(int)ConstantRefusal.OtherWrite]},last=0x{_constantNotMeant.Address:X}+0x{_constantNotMeant.Size:X}/" +
            $"0x{_constantNotMeant.Reader:X}/{_constantNotMeant.Stage}/{(_constantNotMeant.LineFill ? "line" : "word")}/" +
            $"{(_constantNotMeant.InDispatch ? "dispatch" : "stream")}/q{_constantNotMeant.Queue}] " +
            $"sizes=[{string.Join(' ', _constantsBySize.OrderBy(static size => size.Key).Select(static size => $"2^{size.Key}={size.Value.Reads}/{size.Value.Changed}"))}] " +
            $"writers=[{string.Join(' ', _constantsByPair.OrderByDescending(static pair => pair.Value.Changed).ThenByDescending(static pair => pair.Value.Reads)
                .Take(16).Select(static pair => $"0x{pair.Key.Writer:X16}->0x{pair.Key.Reader:X16}={pair.Value.Reads}/{pair.Value.Changed}"))}] " +
            $"ahead=[words:{_constantWordsAhead},dispatches:{_constantDispatchesAhead},gated:{_constantDispatchesGated},checks:{_constantChecksMade},passed:{_constantChecksPassed}," +
            $"wrong_total:{ConstantChecks.Wrong},skipped:{_constantChecksSkipped},not_run:{_constantChecksLost},dropped:{_constantAheadDropped}] " +
            $"waited=[first_time:{_constantAheadUnlearned},unproven:{_constantAheadUnproven},refused_writer:{_constantAheadRefused},full:{_constantAheadFull}] " +
            $"refused_writers={_constantWritersRefused.Count}";

    private void DisposeConstantReads()
    {
        if (_constantCheckPipeline != 0)
        {
            MetalNative.SendVoid(_constantCheckPipeline, SelRelease);
            _constantCheckPipeline = 0;
        }
    }
}
