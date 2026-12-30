// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Which packet or host path asked the worker to wait for the GPU. Every wait costs
/// a frame's worth of latency on an idle GPU, so the counters are per reason: the
/// only way to remove one is to know who asks for it.
/// </summary>
internal enum MetalWaitReason
{
    /// <summary>A WAIT_REG_MEM, a predication packet or another explicit CP wait.</summary>
    CommandProcessor,

    /// <summary>A full GPU synchronization: the GDS paths and the shutdown drain.</summary>
    Synchronize,

    /// <summary>A host read of bytes a GPU-written image owns.</summary>
    ReadImage,

    /// <summary>A host read of bytes a recorded shader store or writeback covers.</summary>
    ReadRange,

    /// <summary>The image cache needed the GPU to finish before touching a texture.</summary>
    ImageCache,

    Other,
}

/// <summary>Which host path recorded a GPU write range.</summary>
internal enum MetalGpuWriteOrigin : byte
{
    StorageBuffer,
    WrittenBinding,

    /// <summary>A store through the device-address page table, at an evaluated range.</summary>
    DeviceAddress,
    Fill,
    Copy,
    ImageWriteback,

    /// <summary>An end-of-pipe label the GPU writes where its packet sits in the stream.</summary>
    EndOfPipeLabel,
    Unbounded,
}

internal static class MetalWaitReasons
{
    public const int Count = (int)MetalWaitReason.Other + 1;

    public static readonly string[] Names =
        ["cp", "sync", "read_image", "read_range", "image_cache", "other"];
}

internal static class MetalGpuWriteOrigins
{
    public const int Count = (int)MetalGpuWriteOrigin.Unbounded + 1;

    public static readonly string[] Names =
        ["storage", "binding", "device_address", "fill", "copy", "writeback", "eop_label", "unbounded"];

    // The same names as GpuWriteRing kinds: each one a GPU command encoded for later.
    public static readonly string[] RingKinds =
        ["gpu:storage", "gpu:binding", "gpu:device_address", "gpu:fill", "gpu:copy", "gpu:writeback", "gpu:eop_label", "gpu:unbounded"];
}

/// <summary>
/// What the asker about a pending write is about to do. A write of a program known to leave some memory alone (MetalCommandBlocks) is
/// left out for the reads that would wait for it, and for nobody else: such waits are what the program has proven itself by, and
/// what such a read got is compared once the write has landed. Everybody else takes another way when a write is pending (an
/// indirect draw stays one, bytes are staged or uploaded in order, the host does not store itself) and has proven nothing.
/// </summary>
[Flags]
internal enum MetalHostRead : byte
{
    /// <summary>None of these: every write counts.</summary>
    None = 0,

    /// <summary>The host reads (or stores) at the stream's position, and waits for what is pending: packets, tables, operands.</summary>
    Commands = 1,

    /// <summary>The words a program's resources are resolved from.</summary>
    Constants = 2,

    /// <summary>A resolution, whose constants may lie in either memory. The range is what it reads, and nothing else.</summary>
    Program = Commands | Constants,
}

/// <summary>
/// The guest byte ranges recorded work may still be writing, each with the
/// submission serial that will finish it. The twin of the Vulkan
/// <c>GuestBufferCache._gpuModifiedRanges</c>: a CPU or command-processor read only
/// has to wait when it overlaps a range whose serial has not completed, and then
/// only for that serial.
///
/// Guest memory is the GPU's memory on this backend, so the alternative — one flag
/// saying "some shader stored somewhere" — serializes the command processor against
/// the GPU on every label poll, indirect-argument read and DMA source read.
///
/// Only the GPU worker thread touches this.
/// </summary>
internal sealed class MetalGpuWriteRanges
{
    // Above this the oldest records are folded together; a folded record covers more
    // bytes than were written, which can only make a read wait when it need not. Demon's
    // Souls keeps more than 512 live and folded two or three times a frame; a folded span
    // over a word no one writes made its once-a-frame resource read wait ~50 ms for the
    // whole queue. A query scans records only when their buckets may cover it.
    // SHARPEMU_METAL_V2_WRITE_RECORDS sets the cap (512 before).
    private static readonly int DefaultMaxRecords =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WRITE_RECORDS"), out var cap) && cap >= 64
            ? cap
            : 4096;

    private readonly int MaxRecords;

    public MetalGpuWriteRanges() : this(DefaultMaxRecords)
    {
    }

    internal MetalGpuWriteRanges(int maxRecords) => MaxRecords = Math.Max(64, maxRecords);

    private struct Record
    {
        public ulong Start;
        public ulong End;
        public ulong Serial;
        // The order of the newest write the record covers, among every write recorded
        // here: which of two overlapping writes in one submission lands last.
        public ulong Sequence;
        public MetalGpuWriteOrigin Origin;

        // The write-fence value signalled after every write this record covers, or zero when
        // only the end of its command buffer says it landed (MetalRenderHost.WriteFences).
        public ulong Fence;

        // One write alone, by its own range (Note's exact): no other write is taken into it.
        public bool Exact;

        // The program whose storage binding the record is, and whether it is only that: whole bindings of at least
        // WholeBindingBytes, no other write taken in (TryListWholeBindings).
        public ulong Writer;
        public bool WholeBinding;

        // Every write in it is a whole binding of a program that is known to leave command memory alone (MetalCommandBlocks):
        // over that memory the record stands for no write.
        public bool Apart;

        // The same for the memory programs read their constants from (ConstantBlocks): what one of them is known to leave alone
        // says nothing about the other.
        public bool ApartConstants;
    }

    /// <summary>The command memory of the submissions that run, and the programs known to leave it alone.</summary>
    public MetalCommandBlocks? CommandBlocks { get; init; }

    /// <summary>
    /// Leaves whole bindings of those programs out of what is pending over command memory. Read as each write is recorded: what
    /// was left out before stays so.
    /// </summary>
    public bool KeepsCommandsApart { get; set; }

    /// <summary>The memory programs of the submissions that run read constants from, and the programs known to leave it alone.</summary>
    public MetalCommandBlocks? ConstantBlocks { get; init; }

    /// <summary>As <see cref="KeepsCommandsApart"/>, for <see cref="ConstantBlocks"/>.</summary>
    public bool KeepsConstantsApart { get; set; }

    // Whether a record that overlaps [address, end) counts as a write over it for this asker. Any thread: when it does not, the
    // blocks it lies in are watched from before this returns, so the caller may read them.
    private bool Counts(in Record record, ulong address, ulong end, ulong completed, MetalHostRead read) =>
        !((read & MetalHostRead.Commands) != 0 && record.Apart && CommandBlocks is { } blocks &&
          blocks.Watch(address, end, record.Writer, record.Serial, completed)) &&
        !((read & MetalHostRead.Constants) != 0 && record.ApartConstants && ConstantBlocks is { } constants &&
          constants.Watch(address, end, record.Writer, record.Serial, completed));

    /// <summary>Whether a write that is left out over command memory is pending. The worker's.</summary>
    public bool HasApart(ulong completed)
    {
        for (var index = 0; index < _count; index++)
        {
            if (_records[index].Apart && _records[index].Serial > completed)
            {
                return true;
            }
        }

        return false;
    }

    private bool HasApartConstants()
    {
        for (var index = 0; index < _count; index++)
        {
            if (_records[index].ApartConstants)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Answers that left a write out may not hold any more: command memory became plain memory, or the programs in
    /// <paramref name="refused"/> are not trusted now. Everything kept from such an answer goes by the version or the stamp.
    /// <paramref name="constants"/>: the memory constants are read from, and who was trusted there.
    /// </summary>
    public void ForgetApart(HashSet<ulong>? refused = null, bool constants = false)
    {
        if (constants ? !HasApartConstants() : !HasApart(0))
        {
            return;
        }

        BeginMutation();
        try
        {
            for (var index = 0; refused is not null && index < _count; index++)
            {
                ref var record = ref _records[index];
                (constants ? ref record.ApartConstants : ref record.Apart) &= !refused.Contains(record.Writer);
            }

            ForgetCleanGranules();
            WatchStamp++;
        }
        finally
        {
            Version++;
            EndMutation();
        }
    }

    /// <summary>
    /// A storage binding this large is an arena many dispatches share: the record says what the program could reach, not
    /// what it stores.
    /// </summary>
    internal const ulong WholeBindingBytes = 1 << 20;

    /// <summary>The program whose storage binding is being noted; zero for any other write.</summary>
    public ulong Writer { get; set; }

    // One range somebody keeps an answer about, and how often a write that could change it was recorded: over the range, or
    // anywhere. Retiring changes nothing: it leaves fewer writes pending.
    private ulong _watchStart = ulong.MaxValue;
    private ulong _watchEnd;

    /// <summary>Moves whenever a write is recorded over the watched range, or one that may be, or another range is watched.</summary>
    public long WatchStamp { get; private set; }

    public void Watch(ulong start, ulong end)
    {
        (_watchStart, _watchEnd) = (start, end);
        WatchStamp++;
    }

    /// <summary>The newest serial <see cref="TryListWholeBindings"/> listed last.</summary>
    public ulong ListedSerial { get; private set; }

    /// <summary>The order of the newest write <see cref="TryListWholeBindings"/> listed last.</summary>
    public ulong ListedSequence { get; private set; }

    /// <summary>What made <see cref="TryListWholeBindings"/> say no last (diagnostic).</summary>
    public string ListRefusedBy { get; set; } = "Nothing";

    /// <summary>The order of the newest write recorded.</summary>
    public ulong LastSequence => _sequence;

    /// <summary>
    /// Keeps the records of whole bindings apart from every other write, and by program. A small store that touches an
    /// arena's record is otherwise taken into it, and nothing tells any more that it was made.
    /// </summary>
    public bool KeepsWholeBindingsApart { get; set; }

    /// <summary>
    /// Lists the pending writes over the range when every one of them is a whole binding of a known program, and the range is
    /// all that is known of what it stores there. False when any other write is pending over it: a store with its own
    /// range, a copy, a fill, a label, a writeback, or one without a known destination.
    /// </summary>
    public bool TryListWholeBindings(ulong address, ulong size, ulong completed, List<(ulong Writer, ulong Bytes, ulong Serial)> writes)
    {
        writes.Clear();
        ListedSequence = 0;
        ListedSerial = 0;
        if (size == 0 || address > ulong.MaxValue - size)
        {
            ListRefusedBy = "Range";
            return false;
        }

        var end = address + size;
        if ((_unboundedSerial > completed || ReachPending(_reaches, address, end, completed) != 0) && !UnboundedCannotReach(address, size, completed))
        {
            ListRefusedBy = "Unbounded";
            return false;
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.Serial > completed && label.End > address && label.Start < end)
            {
                ListRefusedBy = "Label";
                return false;
            }
        }

        for (var index = 0; index < _count; index++)
        {
            ref var record = ref _records[index];
            if (record.Serial <= completed || record.End <= address || record.Start >= end)
            {
                continue;
            }

            if (!record.WholeBinding || record.Writer == 0)
            {
                ListRefusedBy = record.Exact ? "Exact" : record.Origin == MetalGpuWriteOrigin.StorageBuffer ? "Small" : "Other";
                return false;
            }

            ListedSequence = Math.Max(ListedSequence, record.Sequence);
            ListedSerial = Math.Max(ListedSerial, record.Serial);
            writes.Add((record.Writer, record.End - record.Start, record.Serial));
        }

        ListRefusedBy = "Nothing";
        return writes.Count != 0;
    }

    private Record[] _records = new Record[64];
    private int _count;
    // End-of-pipe labels are exact and never folded: they scatter 4-8 byte writes over
    // the whole command area, so a bounding range would block reads of unrelated memory.
    private Record[] _labels = new Record[64];
    private int _labelCount;

    // How many live labels lie on each 4 KiB page. Black Myth: Wukong records some 12,000
    // labels a second and keeps a couple of thousand live while the GPU runs behind, and
    // every pending-write query scanned all of them: ~8 us a query, 8% of the GPU worker.
    // A query whose pages hold no label skips the scan.
    private readonly Dictionary<ulong, int> _labelPages = [];
    private const int LabelPageShift = 12;

    // A query wider than this many pages scans the labels rather than looking each page up.
    private const ulong MaxLabelPageLookups = 64;
    // A write whose destination range is not known: every read waits for it.
    private ulong _unboundedSerial;
    private ulong _unboundedSequence;

    // Stores with no evaluated range that can still only land inside a known reach (MetalWriteReach): each entry the
    // newest serial writing through that reach. Replaced whole on change (never written in place), so a reader off the
    // worker that took the array keeps a consistent one. Past MaxReaches they fold into the plain unbounded serial.
    private (ulong Serial, MetalWriteReach Reach)[] _reaches = [];
    private const int MaxReaches = 16;

    private static ulong ReachPending((ulong Serial, MetalWriteReach Reach)[] reaches, ulong start, ulong end, ulong completed)
    {
        var found = 0UL;
        foreach (var (serial, reach) in reaches)
        {
            if (serial > completed && serial > found && reach.Overlaps(start, end))
            {
                found = serial;
            }
        }

        return found;
    }

    private static bool ReachSince((ulong Serial, MetalWriteReach Reach)[] reaches, ulong start, ulong end, ulong serial)
    {
        foreach (var entry in reaches)
        {
            if (entry.Serial >= serial && entry.Reach.Overlaps(start, end))
            {
                return true;
            }
        }

        return false;
    }

    private static bool ReachCovers((ulong Serial, MetalWriteReach Reach)[] reaches, ulong start, ulong end)
    {
        foreach (var entry in reaches)
        {
            if (entry.Reach.Overlaps(start, end))
            {
                return true;
            }
        }

        return false;
    }
    private ulong _retiredSerial;
    private ulong _sequence;
    private long _recorded;
    private long _folds;

    public int Count => _count + _labelCount;

    public long Recorded => _recorded;

    public long Folds => _folds;

    public bool IsEmpty => _count == 0 && _labelCount == 0 && _unboundedSerial == 0 && _reaches.Length == 0;

    /// <summary>
    /// Changes whenever a write is recorded or the records are cleared; retiring completed
    /// records leaves it alone, since that only ever makes a read wait for less.
    /// </summary>
    // Published last in every mutation, with release semantics: a resolution that reads a version (or the write log's)
    // sees the records of every mutation up to it, so one that starts in the middle of a mutation reads the old version
    // and its take sees the version move. Bumped first, a resolution starting between the bump and the new record
    // read the range as clean, kept the new version and saw nothing move at its take.
    private ulong _version;

    /// <summary>Test seam: runs inside Note, NoteUnbounded, NoteReachUnbounded and Clear, before they change the records.</summary>
    internal Action? MutationProbeForTest { get; set; }

    public ulong Version
    {
        get => Volatile.Read(ref _version);
        private set => Volatile.Write(ref _version, value);
    }

    // Every write recorded lately, newest last, kept after its record retires. Retiring forgets a write, so a
    // program resolution checked after a write it overlaps both landed and retired would take the bytes it read
    // before the write as current (MetalRenderHost.IsConcurrentResolveStillCurrent); the log still has it (LoggedWriteSince).
    // The write that made the log's version v is in slot (v - 1) % WriteLogLength, until WriteLogLength later ones are logged.
    internal const int WriteLogLength = 4096;
    private readonly ulong[] _writeLogStarts = new ulong[WriteLogLength];
    private readonly ulong[] _writeLogEnds = new ulong[WriteLogLength];
    // A slot's reach when it logs a reach-bounded write (its range is then all of memory, narrowed by the reach).
    private readonly MetalWriteReach?[] _writeLogReach = new MetalWriteReach?[WriteLogLength];

    private ulong _writeLogVersion;

    /// <summary>Counts the writes logged; a resolution notes it when it starts reading.</summary>
    public ulong WriteLogVersion
    {
        get => Volatile.Read(ref _writeLogVersion);
        private set => Volatile.Write(ref _writeLogVersion, value);
    }

    private void LogWrite(ulong start, ulong end, MetalWriteReach? reach = null)
    {
        var version = WriteLogVersion;
        var slot = (int)(version % WriteLogLength);
        _writeLogReach[slot] = reach;
        _writeLogStarts[slot] = start;
        _writeLogEnds[slot] = end;
        WriteLogVersion = version + 1;
    }

    /// <summary>
    /// Logs a write the host made in place of GPU work (a clear taken by the image cache, a fill written on the CPU)
    /// without a pending record: nothing waits for it, but a program resolution that began before it and read any of the
    /// bytes is refused at its take (<see cref="LoggedWriteSince"/>). Only the worker, which logs.
    /// </summary>
    public void LogHostWrite(ulong address, ulong size)
    {
        if (size == 0 || address > ulong.MaxValue - size)
        {
            return;
        }

        BeginMutation();
        try
        {
            LogWrite(address, address + size);
        }
        finally
        {
            EndMutation();
        }
    }

    /// <summary>
    /// Whether a write logged after <paramref name="version"/> overlaps the range, retired or not; true too
    /// when the log no longer reaches back that far. Only the worker, which logs, asks.
    /// </summary>
    public bool LoggedWriteSince(ulong version, ulong address, ulong size)
    {
        var logged = WriteLogVersion;
        if (version == logged)
        {
            return false;
        }

        if (logged - version > WriteLogLength)
        {
            return true;
        }

        // The slots of versions version + 1 to logged: one run, or two around the end of the ring.
        var end = size > ulong.MaxValue - address ? ulong.MaxValue : address + size;
        var first = (int)(version % WriteLogLength);
        var count = (int)(logged - version);
        var run = Math.Min(count, WriteLogLength - first);
        return LoggedOver(first, run, address, end) || (run != count && LoggedOver(0, count - run, address, end));
    }

    // Whether a write in the slots [first, first + count) overlaps [address, end). Every take of a resolution asks this for each
    // range it read, over all that was logged since it began, so the slots are looked at two at a time.
    private bool LoggedOver(int first, int count, ulong address, ulong end)
    {
        ref var starts = ref MemoryMarshal.GetArrayDataReference(_writeLogStarts);
        ref var ends = ref MemoryMarshal.GetArrayDataReference(_writeLogEnds);
        var (low, high) = (Vector128.Create(address), Vector128.Create(end));
        // Many dispatches in a row store through one reach: it is asked once.
        MetalWriteReach? missed = null;
        var stop = first + count;
        var index = first;
        while (index < stop)
        {
            if (index + Vector128<ulong>.Count <= stop &&
                (Vector128.LessThan(Vector128.LoadUnsafe(ref starts, (nuint)index), high) &
                 Vector128.GreaterThan(Vector128.LoadUnsafe(ref ends, (nuint)index), low)) == Vector128<ulong>.Zero)
            {
                index += Vector128<ulong>.Count;
                continue;
            }

            if (_writeLogStarts[index] < end && address < _writeLogEnds[index])
            {
                if (_writeLogReach[index] is not { } reach || (!ReferenceEquals(reach, missed) && reach.Overlaps(address, end)))
                {
                    return true;
                }

                missed = reach;
            }

            index++;
        }

        return false;
    }

    /// <summary>
    /// <see cref="LoggedWriteSince"/> off the worker: the log read between two equal even
    /// <see cref="MutationStamp"/> values (every log write happens inside a mutation); null when the worker changed it
    /// meanwhile.
    /// </summary>
    public bool? TryLoggedWriteSinceSnapshot(ulong version, ulong address, ulong size)
    {
        var before = Volatile.Read(ref _mutation);
        if ((before & 1) != 0)
        {
            return null;
        }

        bool logged;
        try
        {
            logged = LoggedWriteSince(version, address, size);
        }
        catch (IndexOutOfRangeException)
        {
            return null;
        }

        Interlocked.MemoryBarrier();
        return Volatile.Read(ref _mutation) == before ? logged : null;
    }

    /// <summary>
    /// Recorded work in <paramref name="serial"/> stores into this range. Returns the
    /// write's sequence (see <see cref="LatestSequence"/>), or zero when nothing was recorded.
    /// </summary>
    /// <param name="exact">Keeps the write in a record of its own. Writes that touch share one record otherwise, and with
    /// it the newest one's sequence: a copy into a constant table that ends where a buffer some dispatch writes begins would
    /// no longer read as the table's last write, which is what lets a read of it be answered without waiting
    /// (MetalRenderHost.CopyReads.cs).</param>
    public ulong Note(
        ulong address,
        ulong size,
        ulong serial,
        MetalGpuWriteOrigin origin = MetalGpuWriteOrigin.StorageBuffer,
        bool exact = false)
    {
        // Every write as recorded, before any folding (SHARPEMU_DIAG_FRAME_OVERLAP=1).
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteGpuWrite(address, size, (SharpEmu.HLE.GpuMemory.OverlapWrite)origin);
        }

        SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuWrite?.Invoke(address, size, (SharpEmu.HLE.GpuMemory.OverlapWrite)origin);

        BeginMutation();
        var recorded = false;
        try
        {
            if (size == 0 || serial == 0 || serial <= _retiredSerial || address > ulong.MaxValue - size)
            {
                return 0;
            }

            _recorded++;
            recorded = true;
            MutationProbeForTest?.Invoke();
            var sequence = ++_sequence;
            var end = address + size;
            if (address < _watchEnd && end > _watchStart)
            {
                WatchStamp++;
            }

            InvalidateClean(address, end);
            NoteNewest(address, end, serial);
            var writer = origin == MetalGpuWriteOrigin.StorageBuffer ? Writer : 0;
            var whole = origin == MetalGpuWriteOrigin.StorageBuffer && !exact && size >= WholeBindingBytes;
            var apart = false;
            if (CommandBlocks is { } blocks)
            {
                if (whole && writer != 0)
                {
                    apart = KeepsCommandsApart && blocks.IsTrusted(writer);
                    blocks.NoteArenaWrite(writer);
                }
                else
                {
                    blocks.NoteWrite(address, end, serial);
                }
            }

            var apartConstants = false;
            if (ConstantBlocks is { } constants)
            {
                if (whole && writer != 0)
                {
                    apartConstants = KeepsConstantsApart && constants.IsTrusted(writer);
                    constants.NoteArenaWrite(writer);
                }
                else
                {
                    constants.NoteWrite(address, end, serial);
                }
            }

            if (origin == MetalGpuWriteOrigin.EndOfPipeLabel)
            {
                NoteLabel(address, end, serial, sequence);
                return sequence;
            }

            // Draws and dispatches bind the same storage range over and over inside one
            // submission, so the newest record almost always absorbs the next one.
            for (var index = _count - 1; index >= 0 && index >= _count - 8; index--)
            {
                ref var candidate = ref _records[index];
                if (candidate.Serial != serial || candidate.End < address || candidate.Start > end ||
                    ((exact || candidate.Exact) && !(exact && candidate.Exact && candidate.Start == address && candidate.End == end)))
                {
                    continue;
                }

                if (whole != candidate.WholeBinding || writer != candidate.Writer)
                {
                    if (KeepsWholeBindingsApart && (whole || candidate.WholeBinding))
                    {
                        continue;
                    }

                    candidate.WholeBinding = false;
                }

                if ((candidate.Apart && !apart) || (candidate.ApartConstants && !apartConstants))
                {
                    // The memo may know command memory as clean that the record was left out over.
                    candidate.Apart &= apart;
                    candidate.ApartConstants &= apartConstants;
                    ForgetCleanGranules();
                }

                if (address < candidate.Start || end > candidate.End)
                {
                    CountRecordBuckets(candidate.Start, candidate.End, -1);
                    candidate.Start = Math.Min(candidate.Start, address);
                    candidate.End = Math.Max(candidate.End, end);
                    CountRecordBuckets(candidate.Start, candidate.End, 1);
                    // The widened record can reach past the span MayCover answers from.
                    WidenBounds(candidate.Start, candidate.End);
                }

                candidate.Sequence = sequence;
                // The new write is not behind the fence the record had.
                candidate.Fence = 0;
                return sequence;
            }

            if (_count == _records.Length)
            {
                if (_records.Length < MaxRecords)
                {
                    Array.Resize(ref _records, _records.Length * 2);
                }
                else
                {
                    FoldOldest();
                }
            }

            _records[_count++] = new Record
            {
                Start = address, End = end, Serial = serial, Sequence = sequence, Origin = origin, Exact = exact, Writer = writer, WholeBinding = whole, Apart = apart,
                ApartConstants = apartConstants,
            };
            CountRecordBuckets(address, end, 1);
            _recordsByOrigin[(int)origin]++;
            WidenBounds(address, end);
            return sequence;
        }
        finally
        {
            // Last: the record (and bounds) first, then the log, then the version (see Version).
            if (size != 0 && address <= ulong.MaxValue - size)
            {
                LogWrite(address, address + size);
            }

            if (recorded)
            {
                Version++;
            }

            EndMutation();
        }
    }

    // The ranges written with the newest serial noted, exact: never folded and never widened
    // past their union. A guest-view bind asks whether the command buffer being recorded wrote
    // its bytes (WrittenSince), and walking every record for that cost Black Myth: Wukong's
    // worker a scan of some 500 records per storage binding. Past MaxNewestRanges a query
    // walks the records instead.
    private (ulong Start, ulong End)[] _newest = new (ulong, ulong)[16];
    private int _newestCount;
    private ulong _newestSerial;
    private bool _newestOverflow;
    private const int MaxNewestRanges = 256;

    private void NoteNewest(ulong start, ulong end, ulong serial)
    {
        if (serial < _newestSerial)
        {
            return;
        }

        if (serial > _newestSerial)
        {
            _newestSerial = serial;
            _newestCount = 0;
            _newestOverflow = false;
        }

        for (var index = _newestCount - 1; index >= 0 && index >= _newestCount - 8; index--)
        {
            ref var range = ref _newest[index];
            if (range.End < start || range.Start > end)
            {
                continue;
            }

            range.Start = Math.Min(range.Start, start);
            range.End = Math.Max(range.End, end);
            return;
        }

        if (_newestCount == MaxNewestRanges)
        {
            _newestOverflow = true;
            return;
        }

        if (_newestCount == _newest.Length)
        {
            Array.Resize(ref _newest, _newest.Length * 2);
        }

        _newest[_newestCount++] = (start, end);
    }

    /// <summary>
    /// Whether work recorded with <paramref name="serial"/> or a later one stores into this range:
    /// <c>PendingSerial(address, size, completed) &gt;= serial</c> for a serial that has not
    /// completed, without walking every record when <paramref name="serial"/> is the newest
    /// noted. Retires nothing.
    /// </summary>
    public bool WrittenSince(ulong address, ulong size, ulong serial)
    {
        if (size == 0 || serial == 0 || address > ulong.MaxValue - size)
        {
            return false;
        }

        if (_unboundedSerial >= serial || ReachSince(_reaches, address, address + size, serial))
        {
            return true;
        }

        if (serial > _newestSerial)
        {
            return false;
        }

        var end = address + size;
        if (serial == _newestSerial && !_newestOverflow)
        {
            for (var index = 0; index < _newestCount; index++)
            {
                ref var range = ref _newest[index];
                if (range.End > address && range.Start < end)
                {
                    return true;
                }
            }

            return false;
        }

        var records = RecordsMayCover(address, end) ? _count : 0;
        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.Serial >= serial && record.End > address && record.Start < end)
            {
                return true;
            }
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.Serial >= serial && label.End > address && label.Start < end)
            {
                return true;
            }
        }

        return false;
    }

    private void NoteLabel(ulong address, ulong end, ulong serial, ulong sequence)
    {
        _recordsByOrigin[(int)MetalGpuWriteOrigin.EndOfPipeLabel]++;
        // The same label is rewritten by consecutive submissions; keep it exact and
        // carry the newest serial.
        for (var index = _labelCount - 1; index >= 0 && index >= _labelCount - 8; index--)
        {
            ref var candidate = ref _labels[index];
            if (candidate.Start == address && candidate.End == end)
            {
                candidate.Serial = Math.Max(candidate.Serial, serial);
                candidate.Sequence = sequence;
                return;
            }
        }

        if (_labelCount == _labels.Length)
        {
            Array.Resize(ref _labels, _labels.Length * 2);
        }

        _labels[_labelCount++] = new Record
        {
            Start = address,
            End = end,
            Serial = serial,
            Sequence = sequence,
            Origin = MetalGpuWriteOrigin.EndOfPipeLabel,
        };
        CountLabelPages(address, end, 1);
        WidenBounds(address, end);
    }

    // Every live record and label lies inside [_boundsStart, _boundsEnd): whatever adds or widens one widens these.
    private void WidenBounds(ulong start, ulong end)
    {
        if (start < _boundsStart)
        {
            _boundsStart = start;
        }

        if (end > _boundsEnd)
        {
            _boundsEnd = end;
        }
    }

    private readonly long[] _recordsByOrigin = new long[MetalGpuWriteOrigins.Count];

    /// <summary>How many records each host path contributed since startup.</summary>
    public long RecordsFrom(MetalGpuWriteOrigin origin) => _recordsByOrigin[(int)origin];

    // SHARPEMU_METAL_V2_PROTECTED_READS=0 turns off answering reads of bytes no shader may store to (UnboundedCannotReach).
    private static readonly bool ProtectedReadsEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_PROTECTED_READS") != "0";

    private const int MaxUnboundedRegionVersions = 64;

    // The guest mapping table's version when each pending store without a known destination was submitted (the oldest
    // of a serial's), by serial in recording order. Replaced, never changed, and only inside a mutation, so the snapshot
    // readers see one consistent array under the mutation stamp.
    private (ulong Serial, long Version)[] _unboundedRegionVersions = [];

    /// <summary>Reads <see cref="PendingSerial"/> answered past a pending unbounded write (UnboundedCannotReach).</summary>
    public long ProtectedReads { get; set; }

    // Inside a mutation.
    private void NoteUnboundedRegionVersion(ulong serial, long version)
    {
        var versions = _unboundedRegionVersions;
        if (serial == 0 || serial <= _retiredSerial)
        {
            return;
        }

        if (versions.Length != 0 && versions[^1].Serial >= serial)
        {
            if (version < versions[^1].Version)
            {
                var updated = ((ulong Serial, long Version)[])versions.Clone();
                updated[^1] = (versions[^1].Serial, version);
                _unboundedRegionVersions = updated;
            }

            return;
        }

        if (versions.Length == MaxUnboundedRegionVersions)
        {
            // The two oldest become one: retired with the newer serial, asked about with the older version.
            var merged = new (ulong Serial, long Version)[versions.Length];
            merged[0] = (versions[1].Serial, Math.Min(versions[0].Version, versions[1].Version));
            Array.Copy(versions, 2, merged, 1, versions.Length - 2);
            merged[^1] = (serial, version);
            _unboundedRegionVersions = merged;
            return;
        }

        _unboundedRegionVersions = [.. versions, (serial, version)];
    }

    // Inside a mutation: the versions of retired serials go.
    private void RetireUnboundedRegionVersions(ulong completed)
    {
        var versions = _unboundedRegionVersions;
        var retired = 0;
        while (retired < versions.Length && versions[retired].Serial <= completed)
        {
            retired++;
        }

        if (retired != 0)
        {
            _unboundedRegionVersions = versions[retired..];
        }
    }

    /// <summary>
    /// Whether every pending store without a known destination (unbounded or within a reach) cannot have reached
    /// [address, address + size): the guest's protections keep every shader store out of those bytes and have since the
    /// oldest of those stores was submitted (KernelMemoryCompatExports.MayGpuWriteSince); on hardware such a store would
    /// have faulted, not landed. A pending store with no submission version recorded (version 0) is asked about from the
    /// start of the journal. Safe on any thread (the array is immutable; the snapshot readers check the stamp after).
    /// </summary>
    private bool UnboundedCannotReach(ulong address, ulong size, ulong completed)
    {
        if (!ProtectedReadsEnabled)
        {
            return false;
        }

        var oldest = long.MaxValue;
        foreach (var entry in _unboundedRegionVersions)
        {
            if (entry.Serial > completed)
            {
                oldest = Math.Min(oldest, entry.Version);
            }
        }

        return oldest != long.MaxValue &&
            !SharpEmu.Libs.Kernel.KernelMemoryCompatExports.MayGpuWriteSince(address, size, oldest);
    }

    /// <summary>The record the last <see cref="PendingSerial"/> call matched.</summary>
    public (ulong Start, ulong End, ulong Serial, MetalGpuWriteOrigin Origin) LastMatch { get; private set; }

    /// <summary>
    /// Recorded work in <paramref name="serial"/> may store anywhere in guest memory.
    /// Every later read waits for it, so this is the shape of the old global flag and
    /// is only recorded when a write really has no known destination.
    /// </summary>
    public void NoteUnbounded(ulong serial, long regionVersion = 0)
    {
        SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuWrite?.Invoke(0, 0, SharpEmu.HLE.GpuMemory.OverlapWrite.Unbounded);
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteGpuWrite(0, 0, SharpEmu.HLE.GpuMemory.OverlapWrite.Unbounded);
        }

        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled)
        {
            SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Active?.Refuse(SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapRefusal.Unbounded);
        }

        BeginMutation();
        try
        {
            MutationProbeForTest?.Invoke();
            Version++;
            WatchStamp++;
            LogWrite(0, ulong.MaxValue);
            NoteUnboundedRegionVersion(serial, regionVersion);
            if (serial != 0 && serial > _retiredSerial && serial >= _unboundedSerial)
            {
                _unboundedSequence = ++_sequence;
            }

            if (serial > _unboundedSerial)
            {
                _unboundedSerial = serial;
                _recordsByOrigin[(int)MetalGpuWriteOrigin.Unbounded]++;
            }
        }
        finally
        {
            // Last, as in Note (see Version).
            LogWrite(0, ulong.MaxValue);
            Version++;
            EndMutation();
        }
    }

    /// <summary>
    /// <see cref="NoteUnbounded"/> for a store that can only land inside <paramref name="reach"/>: a read of bytes
    /// outside it does not wait for <paramref name="serial"/>. Everything else treats it as unbounded would - the
    /// sequence it takes, the bounded writes it does not hide (a bounded record is kept, unlike under a plain unbounded
    /// write) - except that the reads it answers are only those it can reach.
    /// </summary>
    public void NoteReachUnbounded(ulong serial, MetalWriteReach reach, long regionVersion = 0)
    {
        if (serial == 0)
        {
            return;
        }

        BeginMutation();
        try
        {
            Version++;
            WatchStamp++;
            LogWrite(0, ulong.MaxValue, reach);
            MutationProbeForTest?.Invoke();
            NoteUnboundedRegionVersion(serial, regionVersion);
            if (serial > _retiredSerial)
            {
                _unboundedSequence = ++_sequence;
            }

            _recordsByOrigin[(int)MetalGpuWriteOrigin.Unbounded]++;
            for (var index = 0; index < _reaches.Length; index++)
            {
                if (ReferenceEquals(_reaches[index].Reach, reach))
                {
                    if (serial > _reaches[index].Serial)
                    {
                        var updated = (((ulong Serial, MetalWriteReach Reach)[])_reaches.Clone());
                        updated[index] = (serial, reach);
                        _reaches = updated;
                    }

                    return;
                }
            }

            if (_reaches.Length == MaxReaches)
            {
                // Too many distinct reaches pending: they all become one plain unbounded write.
                var newest = serial;
                foreach (var entry in _reaches)
                {
                    newest = Math.Max(newest, entry.Serial);
                }

                _unboundedSerial = Math.Max(_unboundedSerial, newest);
                _reaches = [];
                ReachesFolded++;
                return;
            }

            _reaches = [.. _reaches, (serial, reach)];
        }
        finally
        {
            // Last, as in Note (see Version): a resolution that began before the reach was stored sees a newer version.
            LogWrite(0, ulong.MaxValue, reach);
            Version++;
            EndMutation();
        }
    }

    /// <summary>Times the pending reaches outnumbered <see cref="MaxReaches"/> and became a plain unbounded write.</summary>
    public long ReachesFolded { get; private set; }

    /// <summary>
    /// The serial a read of this range must wait for, or zero when the bytes are not
    /// being written by work that has yet to complete. <paramref name="completed"/> is
    /// the serial the GPU has already signalled.
    /// </summary>
    // The span every live record lies inside. A command-stream read is almost never
    // anywhere near a range a shader wrote, and answering those in two comparisons
    // keeps the GPU-dirty test off the per-packet path: the full test reads the
    // shared event's value, which is a message send.
    private ulong _boundsStart = ulong.MaxValue;
    private ulong _boundsEnd;

    /// <summary>
    /// False when no recorded write can possibly cover these bytes. Cheap enough to
    /// call for every packet the command stream reads, and it touches nothing.
    /// </summary>
    // Odd while the worker changes the records: a reader on another thread (a resolution ahead of the
    // worker) scans them only between two equal even values, so it never trusts a torn view.
    private int _mutation;

    private void BeginMutation()
    {
        NoteMutatingThread();
        Volatile.Write(ref _mutation, _mutation + 1);
        // The odd stamp is seen before anything the mutation writes: a release store alone lets what follows it overtake it,
        // and a reader could then meet a half-made change between two equal even stamps.
        Volatile.WriteBarrier();
    }

    // The records have one writer, the GPU worker; a second thread changing them corrupts the
    // bucket dictionary (an IndexOutOfRangeException in Note, seen in split runs). The first
    // mutating thread is the owner, and a mutation from another prints its stack once.
    private int _mutatingThread;
    private int _foreignMutationReports;

    private void NoteMutatingThread()
    {
        var thread = Environment.CurrentManagedThreadId;
        if (_mutatingThread == 0)
        {
            _mutatingThread = thread;
            return;
        }

        if (thread != _mutatingThread && Interlocked.Increment(ref _foreignMutationReports) <= 4)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] GPU write ranges changed off their owner thread: owner={_mutatingThread} " +
                $"thread={thread} name='{Thread.CurrentThread.Name}'{Environment.NewLine}{Environment.StackTrace}");
        }
    }

    private void EndMutation() => Volatile.Write(ref _mutation, _mutation + 1);

    /// <summary>Changes whenever the worker changes the records (odd while it does); any thread.</summary>
    public int MutationStamp => Volatile.Read(ref _mutation);

    /// <summary>
    /// <see cref="PendingSerial"/> for a thread other than the worker: nothing is retired, and false
    /// when the worker changed the records meanwhile, so the caller treats the bytes as pending.
    /// <paramref name="any"/>: whether a write is pending is all that is asked, and <paramref name="pending"/> is the serial of
    /// one of them, not of the newest.
    /// </summary>
    public bool TryPendingSerialSnapshot(
        ulong address, ulong size, ulong completed, out ulong pending, bool includeUnbounded = true,
        MetalHostRead read = MetalHostRead.None, bool any = false)
    {
        pending = 0;
        var before = Volatile.Read(ref _mutation);
        if ((before & 1) != 0 || size == 0 || address > ulong.MaxValue - size)
        {
            return size == 0 && (before & 1) == 0;
        }

        try
        {
            var end = address + size;
            var found = includeUnbounded && _unboundedSerial > completed ? _unboundedSerial : 0;
            if (includeUnbounded)
            {
                found = Math.Max(found, ReachPending(_reaches, address, end, completed));
                if (found != 0 && UnboundedCannotReach(address, size, completed))
                {
                    found = 0;
                }
            }

            var records = _records;
            // The hashed counts let a query no record or label can reach skip the walks; they
            // change only inside a mutation, which the check below rejects the read over.
            var count = SnapshotMayCover(address, end) ? Math.Min(_count, records.Length) : 0;
            // From the newest: bytes that are written dispatch after dispatch are mostly found there at once.
            for (var index = count - 1; index >= 0 && !(any && found != 0); index--)
            {
                ref readonly var record = ref records[index];
                if (record.Serial > completed && record.Serial > found && record.End > address && record.Start < end &&
                    Counts(in record, address, end, completed, read))
                {
                    found = record.Serial;
                }
            }

            var labels = _labels;
            var labelCount = HashedMayCover(_labelPageHashCounts, address >> LabelPageShift, (end - 1) >> LabelPageShift, MaxLabelPageLookups)
                ? Math.Min(_labelCount, labels.Length)
                : 0;
            for (var index = labelCount - 1; index >= 0 && !(any && found != 0); index--)
            {
                ref readonly var label = ref labels[index];
                if (label.Serial > completed && label.Serial > found && label.End > address && label.Start < end)
                {
                    found = label.Serial;
                }
            }

            pending = found;
        }
        catch (IndexOutOfRangeException)
        {
            return false;
        }

        Interlocked.MemoryBarrier();
        return Volatile.Read(ref _mutation) == before;
    }

    /// <summary>
    /// <see cref="TryPendingSerialSnapshot"/> for every 4-byte word of the 256-byte line at <paramref name="line"/>
    /// at once: bit k of <paramref name="mask"/> is set when a write that has not completed by
    /// <paramref name="completed"/> overlaps bytes [line + 4k, line + 4k + 4). For a 4-byte-aligned range of whole
    /// words inside the line, <c>TryPendingSerialSnapshot(range) pending != 0</c> exactly when one of its words' bits
    /// is set (both are byte-overlap tests over the same records and the same serial). <paramref name="stamp"/> is the
    /// (even) <see cref="MutationStamp"/> the records were read at: while it stands, the records and so the mask are the
    /// same. False when the worker changed the records meanwhile.
    /// </summary>
    public bool TryPendingWordMask(ulong line, ulong completed, out ulong mask, out int stamp, MetalHostRead read = MetalHostRead.None)
    {
        const ulong LineBytes = 256;
        mask = 0;
        stamp = Volatile.Read(ref _mutation);
        if ((stamp & 1) != 0 || line > ulong.MaxValue - LineBytes)
        {
            return false;
        }

        try
        {
            var end = line + LineBytes;
            if ((_unboundedSerial > completed || ReachPending(_reaches, line, end, completed) != 0) &&
                !UnboundedCannotReach(line, LineBytes, completed))
            {
                mask = ulong.MaxValue;
            }
            else
            {
                var records = _records;
                var count = SnapshotMayCover(line, end) ? Math.Min(_count, records.Length) : 0;
                for (var index = 0; index < count; index++)
                {
                    ref readonly var record = ref records[index];
                    if (record.Serial > completed && record.End > line && record.Start < end && Counts(in record, line, end, completed, read))
                    {
                        mask |= LineWordBits(line, record.Start, record.End);
                    }
                }

                var labels = _labels;
                var labelCount = HashedMayCover(_labelPageHashCounts, line >> LabelPageShift, (end - 1) >> LabelPageShift, MaxLabelPageLookups)
                    ? Math.Min(_labelCount, labels.Length)
                    : 0;
                for (var index = 0; index < labelCount; index++)
                {
                    ref readonly var label = ref labels[index];
                    if (label.Serial > completed && label.End > line && label.Start < end)
                    {
                        mask |= LineWordBits(line, label.Start, label.End);
                    }
                }
            }
        }
        catch (IndexOutOfRangeException)
        {
            return false;
        }

        Interlocked.MemoryBarrier();
        return Volatile.Read(ref _mutation) == stamp;
    }

    // The words of the 256-byte line at `line` that bytes [start, end) overlap (end > line, start < line + 256).
    private static ulong LineWordBits(ulong line, ulong start, ulong end)
    {
        var first = (int)((Math.Max(start, line) - line) >> 2);
        var last = (int)((Math.Min(end, line + 256) - 1 - line) >> 2);
        var span = last - first + 1;
        return (span >= 64 ? ulong.MaxValue : (1UL << span) - 1) << first;
    }

    /// <summary>
    /// <see cref="LatestSequence"/> read from another thread, like <see cref="TryPendingSerialSnapshot"/>:
    /// false when the worker changed the records meanwhile (the answer is then unknown).
    /// </summary>
    public bool TryLatestSequenceSnapshot(ulong address, ulong size, out ulong latest, MetalHostRead read = MetalHostRead.None)
    {
        latest = 0;
        var before = Volatile.Read(ref _mutation);
        if ((before & 1) != 0 || size == 0 || address > ulong.MaxValue - size)
        {
            return false;
        }

        try
        {
            var end = address + size;
            var found = _unboundedSerial != 0 || ReachCovers(_reaches, address, end) ? _unboundedSequence : 0;
            var records = _records;
            var count = SnapshotMayCover(address, end) ? Math.Min(_count, records.Length) : 0;
            for (var index = 0; index < count; index++)
            {
                ref readonly var record = ref records[index];
                if (record.Sequence > found && record.End > address && record.Start < end && Counts(in record, address, end, 0, read))
                {
                    found = record.Sequence;
                }
            }

            var labels = _labels;
            var labelCount = HashedMayCover(_labelPageHashCounts, address >> LabelPageShift, (end - 1) >> LabelPageShift, MaxLabelPageLookups)
                ? Math.Min(_labelCount, labels.Length)
                : 0;
            for (var index = 0; index < labelCount; index++)
            {
                ref readonly var label = ref labels[index];
                if (label.Sequence > found && label.End > address && label.Start < end)
                {
                    found = label.Sequence;
                }
            }

            latest = found;
        }
        catch (IndexOutOfRangeException)
        {
            return false;
        }

        Interlocked.MemoryBarrier();
        return Volatile.Read(ref _mutation) == before;
    }

    /// <summary>The newest pending serial over the range by a walk of every record and label,
    /// with no index: the reference the indexed queries are tested against.</summary>
    internal ulong UnindexedPendingSerial(ulong address, ulong size, ulong completed)
    {
        if (size == 0 || address > ulong.MaxValue - size)
        {
            return 0;
        }

        var end = address + size;
        var found = Math.Max(_unboundedSerial > completed ? _unboundedSerial : 0, ReachPending(_reaches, address, end, completed));
        for (var index = 0; index < _count; index++)
        {
            ref var record = ref _records[index];
            if (record.Serial > completed && record.Serial > found && record.End > address && record.Start < end)
            {
                found = record.Serial;
            }
        }

        for (var index = 0; index < _labelCount; index++)
        {
            ref var label = ref _labels[index];
            if (label.Serial > completed && label.Serial > found && label.End > address && label.Start < end)
            {
                found = label.Serial;
            }
        }

        return found;
    }

    // 256-byte granules no live record or label overlaps, kept for the stream's reads: the
    // command stream asks about every packet and register table it reads, thousands a frame,
    // and the records' 2 MiB buckets and the label pages cannot tell a read next to a
    // scattered label from one far from any, so the answer was a walk of them all (Silent Hill:
    // the top self-time item of its GPU worker). Live records leave only by Retire and Clear,
    // which can only make a granule cleaner, and arrive only through Note (its range's granules
    // are dropped there) or merge in FoldOldest (everything is dropped), so a granule kept here
    // has no overlapping record whatever serial the next query completes. The unbounded serial
    // is not part of it: PendingSerial reads that for every query. Worker thread only, like Note.
    // SHARPEMU_METAL_V2_WRITE_CLEAN_MEMO=0 walks the records for every query again.
    private static readonly bool CleanMemoEnabled =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_WRITE_CLEAN_MEMO");
    private const int CleanGranuleShift = 8;
    private const int CleanSlotBits = 10;
    // A query wider than this many granules is not looked up.
    private const ulong MaxCleanGranules = 16;
    // By what the asker may leave out (MetalHostRead): what is clean for a reader of constants is not for an upload.
    private readonly ulong[][] _cleanGranules = [.. Enumerable.Range(0, (int)MetalHostRead.Program + 1).Select(static _ => new ulong[1 << CleanSlotBits])];

    // A slot holds the granule under the stamp it was found clean at, so everything is forgotten by moving the stamp: every
    // write of more than MaxCleanGranules forgets, thousands a frame, and clearing the tables for each was a tenth of what
    // binding storage buffers cost. A granule past CleanGranuleBits (no guest address is) is not kept.
    private const int CleanGranuleBits = 40;
    internal const ulong MaxCleanStamp = ulong.MaxValue >> CleanGranuleBits;

    // Never 0: an empty slot matches no granule.
    private ulong _cleanStamp = 1;

    /// <summary>Test seam: the stamp clean granules are kept under.</summary>
    internal ulong CleanStampForTest
    {
        get => _cleanStamp;
        set => _cleanStamp = value;
    }

    private void ForgetCleanGranules()
    {
        if (_cleanStamp != MaxCleanStamp)
        {
            _cleanStamp++;
            return;
        }

        // The stamps start over: what is left from the first ones would hold again.
        foreach (var clean in _cleanGranules)
        {
            Array.Clear(clean);
        }

        _cleanStamp = 1;
    }

    private ulong CleanKey(ulong granule) => (_cleanStamp << CleanGranuleBits) | granule;

    private static int CleanSlot(ulong granule) => (int)((granule * 0x9E3779B97F4A7C15UL) >> (64 - CleanSlotBits));

    private void InvalidateClean(ulong address, ulong end)
    {
        var first = address >> CleanGranuleShift;
        var last = (end - 1) >> CleanGranuleShift;
        if (last - first >= MaxCleanGranules)
        {
            ForgetCleanGranules();
            return;
        }

        foreach (var clean in _cleanGranules)
        {
            for (var granule = first; granule <= last; granule++)
            {
                ref var slot = ref clean[CleanSlot(granule)];
                if (slot == CleanKey(granule))
                {
                    slot = 0;
                }
            }
        }
    }

    // True when no live record or label overlaps [address, end): every granule it touches is
    // known clean, or the one walk of the granule-aligned span finds nothing, which makes them so.
    private bool TryAnswerCleanGranules(ulong address, ulong end, MetalHostRead read)
    {
        var clean = _cleanGranules[(int)read];
        var first = address >> CleanGranuleShift;
        var last = (end - 1) >> CleanGranuleShift;
        if (last - first >= MaxCleanGranules || last >= 1UL << CleanGranuleBits)
        {
            return false;
        }

        var known = true;
        for (var granule = first; granule <= last; granule++)
        {
            if (clean[CleanSlot(granule)] != CleanKey(granule))
            {
                known = false;
                break;
            }
        }

        if (known)
        {
            return true;
        }

        if (AnyLiveOverlap(first << CleanGranuleShift, (last + 1) << CleanGranuleShift, read))
        {
            return false;
        }

        for (var granule = first; granule <= last; granule++)
        {
            clean[CleanSlot(granule)] = CleanKey(granule);
        }

        return true;
    }

    private bool AnyLiveOverlap(ulong address, ulong end, MetalHostRead read)
    {
        var records = RecordsMayCover(address, end) ? _count : 0;
        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.End > address && record.Start < end && Counts(in record, address, end, _retiredSerial, read))
            {
                return true;
            }
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.End > address && label.Start < end)
            {
                return true;
            }
        }

        return false;
    }

    public bool MayCover(ulong address, ulong size) =>
        _unboundedSerial != 0 ||
        (_reaches.Length != 0 && size != 0 && address <= ulong.MaxValue - size && ReachCovers(_reaches, address, address + size)) ||
        ((_count != 0 || _labelCount != 0) && size != 0 && address < _boundsEnd && _boundsStart < address + size);

    public ulong PendingSerial(ulong address, ulong size, ulong completed, MetalHostRead read = MetalHostRead.None)
    {
        Retire(completed);
        if (size == 0 || address > ulong.MaxValue - size)
        {
            return 0;
        }

        var end = address + size;
        var pending = Math.Max(_unboundedSerial > completed ? _unboundedSerial : 0, ReachPending(_reaches, address, end, completed));
        var protectedRead = pending != 0 && UnboundedCannotReach(address, size, completed);
        if (protectedRead)
        {
            // No store without a known destination can have reached these bytes: only the bounded records answer.
            pending = 0;
            ProtectedReads++;
        }

        if (pending != 0)
        {
            LastMatch = (0, ulong.MaxValue, pending, MetalGpuWriteOrigin.Unbounded);
        }
        // The memo asks about whole granules, and a write left out over constants is compared with the very words that were asked
        // about: it counts here, and the walk below asks about the read itself.
        else if (!protectedRead && CleanMemoEnabled && TryAnswerCleanGranules(address, end, read & ~MetalHostRead.Constants))
        {
            return 0;
        }

        var records = RecordsMayCover(address, end) ? _count : 0;

        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.Serial > pending && record.End > address && record.Start < end && Counts(in record, address, end, completed, read))
            {
                pending = record.Serial;
                LastMatch = (record.Start, record.End, record.Serial, record.Origin);
            }
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.Serial > pending && label.End > address && label.Start < end)
            {
                pending = label.Serial;
                LastMatch = (label.Start, label.End, label.Serial, label.Origin);
            }
        }

        return pending;
    }

    /// <summary>
    /// The newest write with a known range (a record or a label, not a store that could land anywhere) over the bytes that
    /// the GPU has not finished; serial 0 when there is none.
    /// </summary>
    public (ulong Serial, ulong Start, ulong End, MetalGpuWriteOrigin Origin) PendingKnownWrite(ulong address, ulong size, ulong completed)
    {
        Retire(completed);
        (ulong Serial, ulong Start, ulong End, MetalGpuWriteOrigin Origin) newest = default;
        if (size == 0 || address > ulong.MaxValue - size)
        {
            return newest;
        }

        var end = address + size;
        var records = RecordsMayCover(address, end) ? _count : 0;
        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.Serial > completed && record.Serial > newest.Serial && record.End > address && record.Start < end)
            {
                newest = (record.Serial, record.Start, record.End, record.Origin);
            }
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.Serial > completed && label.Serial > newest.Serial && label.End > address && label.Start < end)
            {
                newest = (label.Serial, label.Start, label.End, label.Origin);
            }
        }

        return newest;
    }

    /// <summary>
    /// A write fence with this value is encoded after every write recorded so far in
    /// <paramref name="serial"/>: each of its records without a fence takes this one. Labels and
    /// unbounded writes keep waiting for the serial, and so does a record over bytes a write the caller still
    /// holds back stores into (<paramref name="held"/>): recorded, but encoded only after the fence.
    /// </summary>
    public void StampFence(ulong serial, ulong fence, Func<ulong, ulong, bool>? held = null)
    {
        BeginMutation();
        try
        {
            for (var index = 0; index < _count; index++)
            {
                ref var record = ref _records[index];
                if (record.Serial == serial && record.Fence == 0 && held?.Invoke(record.Start, record.End - record.Start) != true)
                {
                    record.Fence = fence;
                }
            }
        }
        finally
        {
            EndMutation();
        }
    }

    /// <summary>
    /// The write fence after which every write over the range recorded in <paramref name="serial"/>
    /// (the newest pending serial over it, as <see cref="PendingSerial"/> returned) has landed, or
    /// zero when one of them has no fence: a label, an unbounded write, or a record noted since.
    /// Writes of older serials are not covered; the caller waits for those serials.
    /// </summary>
    public ulong WriteFence(ulong address, ulong size, ulong serial)
    {
        if (size == 0 || serial == 0 || address > ulong.MaxValue - size || _unboundedSerial >= serial ||
            ReachSince(_reaches, address, address + size, serial))
        {
            return 0;
        }

        var end = address + size;
        var fence = 0UL;
        var records = RecordsMayCover(address, end) ? _count : 0;
        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.Serial < serial || record.End <= address || record.Start >= end)
            {
                continue;
            }

            if (record.Serial > serial || record.Fence == 0)
            {
                return 0;
            }

            fence = Math.Max(fence, record.Fence);
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.Serial >= serial && label.End > address && label.Start < end)
            {
                return 0;
            }
        }

        return fence;
    }

    /// <summary>
    /// <see cref="PendingSerial"/> for each of <c>pending.Length</c> adjacent slices of
    /// <paramref name="sliceSize"/> bytes from <paramref name="address"/>, as whether it is
    /// non-zero, in one pass over the records: a slice is marked when it would wait. True
    /// when any is. Slices already marked stay marked.
    /// </summary>
    public bool MarkPending(ulong address, ulong sliceSize, ulong completed, Span<bool> pending)
    {
        Retire(completed);
        var count = (ulong)pending.Length;
        if (sliceSize == 0 || count == 0 || sliceSize > (ulong.MaxValue - address) / count)
        {
            return false;
        }

        if (_unboundedSerial > completed || ReachPending(_reaches, address, address + sliceSize * count, completed) != 0)
        {
            pending.Fill(true);
            return true;
        }

        // Every live record is past the retired serial, so any overlapping one makes a slice wait.
        var end = address + sliceSize * count;
        var any = false;
        var records = RecordsMayCover(address, end) ? _count : 0;
        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.End > address && record.Start < end)
            {
                MarkSlices(pending, address, sliceSize, record.Start, record.End);
                any = true;
            }
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.End > address && label.Start < end)
            {
                MarkSlices(pending, address, sliceSize, label.Start, label.End);
                any = true;
            }
        }

        return any;
    }

    // Marks the slices [start, end) overlaps; it overlaps at least one.
    private static void MarkSlices(Span<bool> pending, ulong address, ulong sliceSize, ulong start, ulong end)
    {
        var first = start <= address ? 0 : (start - address) / sliceSize;
        var last = Math.Min((end - address - 1) / sliceSize, (ulong)pending.Length - 1);
        pending[(int)first..((int)last + 1)].Fill(true);
    }

    /// <summary>
    /// The sequence of the newest recorded write overlapping this range, or zero when no
    /// live record does. Every write gets a larger sequence than the ones recorded before
    /// it, and a merged or folded record carries the largest of its parts, so a write is
    /// the last to land over a range only when its sequence is this value. Call after
    /// <see cref="PendingSerial"/>, which retires what has completed.
    /// </summary>
    public ulong LatestSequence(ulong address, ulong size, MetalHostRead read = MetalHostRead.None)
    {
        if (size == 0 || address > ulong.MaxValue - size)
        {
            return 0;
        }

        var end = address + size;
        var latest = _unboundedSerial != 0 || ReachCovers(_reaches, address, end) ? _unboundedSequence : 0;
        var records = RecordsMayCover(address, end) ? _count : 0;
        for (var index = 0; index < records; index++)
        {
            ref var record = ref _records[index];
            if (record.Sequence > latest && record.End > address && record.Start < end && Counts(in record, address, end, _retiredSerial, read))
            {
                latest = record.Sequence;
            }
        }

        var labels = LabelPagesMayCover(address, end) ? _labelCount : 0;
        for (var index = 0; index < labels; index++)
        {
            ref var label = ref _labels[index];
            if (label.Sequence > latest && label.End > address && label.Start < end)
            {
                latest = label.Sequence;
            }
        }

        return latest;
    }

    // How many records reach into each 2 MiB bucket, for records spanning at most MaxRecordBuckets
    // of them; the wider ones are listed by their extents. A query whose buckets hold none and that
    // no wide record reaches skips the walk of every record: the command processor reads its
    // register tables, labels and operands through here (Grand Theft Auto V: ~400,000 queries a
    // second over some 200 records each, nearly all finding nothing), and Black Myth: Wukong keeps
    // a 128 MiB written range live nearly all the time. Kept by the worker alone, like the records.
    private readonly Dictionary<ulong, int> _recordBuckets = [];
    private readonly List<(ulong Start, ulong End)> _wideRecords = [];
    private const int RecordBucketShift = 21;
    private const ulong MaxRecordBuckets = 32;

    // A query reaching more buckets than this walks the records rather than looking each one up.
    private const ulong MaxRecordBucketLookups = 16;

    // The same counts folded into fixed arrays by a hash of the bucket (records) and of the 4 KiB
    // page (labels), with the wide records counted, for TryPendingSerialSnapshot: another thread
    // can read an int array as the worker changes it, which it cannot do with the dictionaries.
    // A collision only makes a query walk.
    private const int HashSlotBits = 12;
    private readonly int[] _bucketHashCounts = new int[1 << HashSlotBits];
    private readonly int[] _labelPageHashCounts = new int[1 << HashSlotBits];
    private int _wideRecordCount;

    // The extents of the wide records for those readers, the first _wideRecordCount of them; with more than fit, every query walks.
    private const int MaxWideExtents = 32;
    private readonly (ulong Start, ulong End)[] _wideExtents = new (ulong, ulong)[MaxWideExtents];

    // Inside a mutation.
    private void PublishWideRecords()
    {
        var wide = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_wideRecords);
        _wideRecordCount = wide.Length;
        if (wide.Length <= MaxWideExtents)
        {
            wide.CopyTo(_wideExtents);
        }
    }

    // RecordsMayCover for a reader off the worker, good only while the mutation stamp stands: false only when no live record
    // can reach into [address, end).
    internal bool SnapshotMayCover(ulong address, ulong end)
    {
        var wide = Volatile.Read(ref _wideRecordCount);
        if (wide > MaxWideExtents)
        {
            return true;
        }

        for (var index = 0; index < wide; index++)
        {
            ref readonly var extent = ref _wideExtents[index];
            if (extent.End > address && extent.Start < end)
            {
                return true;
            }
        }

        return HashedMayCover(_bucketHashCounts, address >> RecordBucketShift, (end - 1) >> RecordBucketShift, MaxRecordBucketLookups);
    }

    private static int HashSlot(ulong key) => (int)((key * 0x9E3779B97F4A7C15UL) >> (64 - HashSlotBits));

    // Whether any hashed count of keys first..last is non-zero; true for a range too wide to look up.
    private static bool HashedMayCover(int[] counts, ulong first, ulong last, ulong maxLookups)
    {
        if (last - first >= maxLookups)
        {
            return true;
        }

        for (var key = first; key <= last; key++)
        {
            if (Volatile.Read(ref counts[HashSlot(key)]) != 0)
            {
                return true;
            }
        }

        return false;
    }

    private void CountRecordBuckets(ulong start, ulong end, int delta)
    {
        var first = start >> RecordBucketShift;
        var last = (end - 1) >> RecordBucketShift;
        if (last - first >= MaxRecordBuckets)
        {
            if (delta > 0)
            {
                _wideRecords.Add((start, end));
            }
            else
            {
                _wideRecords.Remove((start, end));
            }

            PublishWideRecords();
            return;
        }

        for (var bucket = first; bucket <= last; bucket++)
        {
            _bucketHashCounts[HashSlot(bucket)] += delta;
            ref var count = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(_recordBuckets, bucket, out _);
            count += delta;
            if (count == 0)
            {
                _recordBuckets.Remove(bucket);
            }
        }
    }

    // Whether a live record may reach into [address, end): false only when none can.
    private bool RecordsMayCover(ulong address, ulong end)
    {
        if (_count == 0)
        {
            return false;
        }

        foreach (var (start, wideEnd) in _wideRecords)
        {
            if (wideEnd > address && start < end)
            {
                return true;
            }
        }

        var first = address >> RecordBucketShift;
        var last = (end - 1) >> RecordBucketShift;
        if (last - first >= MaxRecordBucketLookups)
        {
            return true;
        }

        for (var bucket = first; bucket <= last; bucket++)
        {
            if (_recordBuckets.ContainsKey(bucket))
            {
                return true;
            }
        }

        return false;
    }

    private void CountLabelPages(ulong start, ulong end, int delta)
    {
        for (var page = start >> LabelPageShift; page <= (end - 1) >> LabelPageShift; page++)
        {
            _labelPageHashCounts[HashSlot(page)] += delta;
            var count = _labelPages.GetValueOrDefault(page) + delta;
            if (count > 0)
            {
                _labelPages[page] = count;
            }
            else
            {
                _labelPages.Remove(page);
            }
        }
    }

    // Whether a live label may lie in [address, end): a page lookup per page for a narrow
    // query, true (scan them) for a wide one.
    private bool LabelPagesMayCover(ulong address, ulong end)
    {
        if (_labelCount == 0)
        {
            return false;
        }

        var first = address >> LabelPageShift;
        var last = (end - 1) >> LabelPageShift;
        if (last - first >= MaxLabelPageLookups)
        {
            return true;
        }

        for (var page = first; page <= last; page++)
        {
            if (_labelPages.ContainsKey(page))
            {
                return true;
            }
        }

        return false;
    }

    // Apart from Retire: its lambdas over the serial are made on entry, and few calls have a reach to drop.
    private void RetireReaches(ulong completed)
    {
        if (_reaches.Any(entry => entry.Serial <= completed))
        {
            _reaches = _reaches.Where(entry => entry.Serial > completed).ToArray();
        }
    }

    /// <summary>Drops every record the GPU has finished.</summary>
    public void Retire(ulong completed)
    {
        // Most calls find nothing new to retire, and change nothing a reader on another thread sees.
        if (completed <= _retiredSerial)
        {
            return;
        }

        BeginMutation();
        try
        {
            _retiredSerial = completed;
            if (_unboundedSerial <= completed)
            {
                _unboundedSerial = 0;
            }

            RetireUnboundedRegionVersions(completed);

            if (_reaches.Length != 0)
            {
                RetireReaches(completed);
            }

            var kept = 0;
            var start = ulong.MaxValue;
            var end = 0UL;
            for (var index = 0; index < _count; index++)
            {
                if (_records[index].Serial <= completed)
                {
                    CountRecordBuckets(_records[index].Start, _records[index].End, -1);
                    continue;
                }

                ref var record = ref _records[index];
                if (record.Start < start)
                {
                    start = record.Start;
                }

                if (record.End > end)
                {
                    end = record.End;
                }

                _records[kept++] = record;
            }

            _count = kept;
            kept = 0;
            for (var index = 0; index < _labelCount; index++)
            {
                ref var label = ref _labels[index];
                if (label.Serial <= completed)
                {
                    CountLabelPages(label.Start, label.End, -1);
                    continue;
                }

                start = Math.Min(start, label.Start);
                end = Math.Max(end, label.End);
                _labels[kept++] = label;
            }

            _labelCount = kept;
            _boundsStart = start;
            _boundsEnd = end;
        }
        finally
        {
            EndMutation();
        }
    }

    /// <summary>Everything recorded has completed.</summary>
    public void Clear(ulong completed)
    {
        BeginMutation();
        try
        {
            MutationProbeForTest?.Invoke();
            _count = 0;
            _recordBuckets.Clear();
            _wideRecords.Clear();
            Array.Clear(_bucketHashCounts);
            _wideRecordCount = 0;
            _labelCount = 0;
            _newestCount = 0;
            _newestOverflow = false;
            _labelPages.Clear();
            Array.Clear(_labelPageHashCounts);
            _unboundedSerial = 0;
            _reaches = [];
            _unboundedRegionVersions = [];
            _boundsStart = ulong.MaxValue;
            _boundsEnd = 0;
            if (completed > _retiredSerial)
            {
                _retiredSerial = completed;
            }
        }
        finally
        {
            // Last, as in Note (see Version).
            Version++;
            EndMutation();
        }
    }

    // Folds the oldest half of the records into at most a quarter as many, by address.
    // Only the closest neighbours merge (smallest gaps first), so a folded record never
    // spans unrelated memory when anything tighter is available. A merged record keeps
    // the NEWEST serial of its parts: a read overlapping any part waits at least as long
    // as it did before, which can only over-wait, never miss a write.
    private void FoldOldest()
    {
        _folds++;
        WatchStamp++;
        var half = _count / 2;
        var old = _records.AsSpan(0, half);
        old.Sort(static (a, b) => a.Start.CompareTo(b.Start));

        var target = Math.Max(1, half / 2);
        var merges = half - target;
        var gaps = new ulong[half - 1];
        for (var index = 1; index < half; index++)
        {
            // Overlapping neighbours have no gap; a record nested in an earlier, longer
            // one is handled by the running end below.
            gaps[index - 1] = old[index].Start > old[index - 1].End ? old[index].Start - old[index - 1].End : 0;
        }

        var sorted = (ulong[])gaps.Clone();
        Array.Sort(sorted);
        var threshold = merges <= 0 ? 0 : sorted[Math.Min(merges, sorted.Length) - 1];

        var folded = new List<Record>(target + 8) { old[0] };
        for (var index = 1; index < half; index++)
        {
            var current = old[index];
            var last = folded[^1];
            if (current.Start <= last.End || gaps[index - 1] <= threshold)
            {
                if (current.Serial > last.Serial)
                {
                    last.Serial = current.Serial;
                    last.Origin = current.Origin;
                }

                last.Sequence = Math.Max(last.Sequence, current.Sequence);
                last.Fence = 0;
                last.Exact = false;
                last.WholeBinding = false;
                last.Apart = false;
                last.ApartConstants = false;

                last.End = Math.Max(last.End, current.End);
                folded[^1] = last;
            }
            else
            {
                folded.Add(current);
            }
        }

        var tail = _count - half;
        var kept = folded.Count;
        Array.Copy(_records, half, _records, kept, tail);
        for (var index = 0; index < kept; index++)
        {
            _records[index] = folded[index];
        }

        _count = kept + tail;
        // A merged record spans the gaps between the ones it took in.
        ForgetCleanGranules();
        _recordBuckets.Clear();
        _wideRecords.Clear();
        Array.Clear(_bucketHashCounts);
        _wideRecordCount = 0;
        for (var index = 0; index < _count; index++)
        {
            CountRecordBuckets(_records[index].Start, _records[index].End, 1);
        }
    }
}
