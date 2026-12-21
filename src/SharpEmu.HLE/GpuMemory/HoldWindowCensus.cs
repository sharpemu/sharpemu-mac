// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SharpEmu.HLE.GpuMemory;

/// <summary>
/// SHARPEMU_DIAG_FRAME_OVERLAP=1 with SHARPEMU_DIAG_FRAME_OVERLAP_ARM=hold (diagnostic, measurement only, changes no
/// scheduling): the dependency proof a single-queue commit hold needs. The hold would keep the command buffers still
/// in flight when the first post-present buffer is committed (the "hold set": serials after the completed value at
/// that commit, up to the present buffer P) uncommitted until the post-present buffers P+1.. are committed, and commit
/// those first. That is sound only if
/// <list type="number">
/// <item>(A) nothing the post buffers read was last written by a hold-set buffer (it would read the value from before
/// it), and nothing they write is read or written by a hold-set buffer (the held buffers would see next-frame data,
/// or a write order would flip). Every in-place read, image sample, render target and GPU write is recorded per
/// command buffer and op; for each post-buffer read the last writer is searched back through the recent stream.</item>
/// <item>(B) nothing the guest (or the host on its behalf, while recording the next frame) does between the guest's
/// release and the hold set's real end touches what the hold set reads or writes. Today the hold set completes before
/// the release, so the window is measured instead: for every Nth frame, when the present buffer completes (the hold
/// set is then done and the guest is a millisecond from its release), the pages the hold set writes get a read watch
/// and the pages it reads a write watch, for SHARPEMU_DIAG_HOLD_WINDOW_MS (default 45, about the hold set's GPU time).
/// Every guest fault in that window is attributed byte by byte to the hold-set range that holds it (labels apart,
/// since loading a label is a wait, not a hazard), and so are the host's record-time copies (staged reads) and
/// command-processor writes.</item>
/// </list>
/// Output: [HOLD-CENSUS] lines (one per sampled frame for A and one per window for B, hazard details within a
/// budget, and a cumulative table every 32 sampled frames). Device-address programs can reach ranges nothing
/// resolved; those reads are not seen, so (A) is a lower bound on dependencies, as are watch hits in (B).
/// </summary>
public sealed class HoldWindowCensus
{
    private const ulong PageBytes = TrackerLayout.PageBytes;
    private const ulong HugeRangeBytes = 256UL << 20;
    private const int HistoryBuffers = 160;
    private const int MaxPostBuffers = 8;
    private const int DetailBudget = 600;
    private const byte KindImage = 0xFF;

    internal readonly record struct Access(ulong Address, ulong Size, byte Kind, bool Image, bool Staged, int Op, ulong Program);

    internal sealed class Buffer
    {
        public ulong Serial;
        public bool Present;
        public readonly List<Access> Reads = new();
        public readonly List<Access> Writes = new();
        public readonly List<ulong[]> OpPrograms = new();
        public bool Unbounded;

        public ulong ProgramOf(int op) => op < OpPrograms.Count && OpPrograms[op].Length > 0 ? OpPrograms[op][^1] : 0;
    }

    internal sealed class Frame
    {
        public long Index;
        public ulong Present, PreviousPresent;
        public ulong CompletedAtFirstPost = ulong.MaxValue;
        public readonly List<Buffer> Post = new();
        public bool PostClosed, Sampled, Analysed, Armed, Disarmed;
        public long ArmTicks, DeadlineTicks;
        public double Seconds;
        public List<Buffer> Hold = new();
        // (B) counters.
        public int ArmedRead, ArmedWrite, SkippedRead, HugeRanges;
        public int LoadLabel, LoadData, LoadNeighbour, StoreRead, StoreWrite, StoreNeighbour, LoadAnyOther, StoreAnyOther;
        public int HostStaged, HostCpWrite, HostCpWriteRead, HostManaged;
        public readonly List<double> HazardMs = new();
    }

    private readonly IFrameOverlapWatches? _watches;
    private readonly Func<long> _clock;
    private readonly int _sampleEvery;
    private readonly long _windowTicks;
    private readonly long _afterTicks;
    private readonly long _gapTicks;
    private readonly int _maxPages;
    private readonly bool _armReads;
    private readonly long _startTicks;
    private readonly object _gate = new();

    private Buffer _open = new();
    private readonly List<ulong> _opPrograms = new();
    private readonly List<Buffer> _history = new();
    private Frame? _collecting;
    private readonly List<Frame> _frames = new();
    private Frame? _window;
    private readonly Dictionary<ulong, byte> _pages = new();
    private ulong _completed;
    private ulong _lastPresent;
    private long _frameCount, _lastCommitTicks;
    private int _details;
    private int _sampledFrames;

    // Cumulative (A) table: (post index, reader program, kind) -> counts by last-writer class.
    private readonly Dictionary<(int Post, ulong Program, byte Kind, bool Image), long[]> _readTable = new();
    private readonly Dictionary<(int Post, ulong Program, byte Kind, bool Image), (ulong Address, ulong Size, ulong Writer, long Offset)> _readExample = new();
    private readonly Dictionary<string, long> _hazardTable = new();

    internal static readonly string[] ClassNames = ["same_buffer", "post", "hold", "front", "older", "none"];
    private const int ClassSame = 0, ClassPost = 1, ClassHold = 2, ClassFront = 3, ClassOlder = 4, ClassNone = 5;

    public HoldWindowCensus(IFrameOverlapWatches? watches, Func<long> clock, int sampleEvery, double windowMs, double afterSeconds,
        double gapMs, int maxPages, bool armReads)
    {
        _watches = watches;
        _clock = clock;
        _sampleEvery = Math.Max(1, sampleEvery);
        _windowTicks = (long)(windowMs * Stopwatch.Frequency / 1000.0);
        _afterTicks = (long)(afterSeconds * Stopwatch.Frequency);
        _gapTicks = (long)(gapMs * Stopwatch.Frequency / 1000.0);
        _maxPages = Math.Max(1, maxPages);
        _armReads = armReads;
        _startTicks = clock();
    }

    internal Action<string> Output { get; set; } = line => Console.Error.WriteLine(line);

    // ---- recording (worker) ---------------------------------------------------------------

    public void MarkRead(ulong address, ulong size, OverlapTag tag, bool staged)
    {
        if (size == 0 || size > ulong.MaxValue - address)
        {
            return;
        }

        lock (_gate)
        {
            _open.Reads.Add(new Access(address, size, (byte)tag, false, staged, _open.OpPrograms.Count, 0));
            if (staged && _window is { Armed: true, Disarmed: false } window)
            {
                // The host copies these bytes now, while recording the next frame: under the hold the held buffers
                // could still be about to write them.
                if (FindWrite(window.Hold, address, size, out var buffer, out var write))
                {
                    window.HostStaged++;
                    Hazard(window, $"host_staged_read_of_hold_write tag={OverlapTagName((byte)tag)} writer_origin={OriginName(write.Kind)} writer_prog={write.Program:X16}",
                        address, size, buffer!, write);
                }
            }
        }
    }

    public void NoteWrite(ulong address, ulong size, OverlapWrite origin, OverlapTag tag, ulong program)
    {
        if (origin == OverlapWrite.Unbounded)
        {
            lock (_gate)
            {
                _open.Unbounded = true;
            }

            return;
        }

        if (size == 0 || size > ulong.MaxValue - address)
        {
            return;
        }

        lock (_gate)
        {
            _open.Writes.Add(new Access(address, size, (byte)origin, false, false, _open.OpPrograms.Count, program));
            if (origin == OverlapWrite.CpWrite && _window is { Armed: true, Disarmed: false } window)
            {
                // Command-processor writes are executed by the host at record time.
                if (FindWrite(window.Hold, address, size, out var buffer, out var write))
                {
                    window.HostCpWrite++;
                    Hazard(window, $"host_cp_write_over_hold_write writer_origin={OriginName(write.Kind)}", address, size, buffer!, write);
                }
                else if (FindRead(window.Hold, address, size, out buffer, out var read))
                {
                    window.HostCpWriteRead++;
                    Hazard(window, $"host_cp_write_into_hold_read tag={OverlapTagName(read.Kind)}", address, size, buffer!, read);
                }
            }
        }
    }

    /// <summary>A managed (HLE) write into guest memory: it never faults, so it is checked here.</summary>
    public void NoteManagedWrite(ulong address, ulong size)
    {
        if (Volatile.Read(ref _window) is null || size == 0 || size > ulong.MaxValue - address)
        {
            return;
        }

        lock (_gate)
        {
            if (_window is not { Armed: true, Disarmed: false } window)
            {
                return;
            }

            if (FindRead(window.Hold, address, size, out var buffer, out var read))
            {
                window.HostManaged++;
                Hazard(window, "hle_write_into_hold_read", address, size, buffer!, read);
            }
            else if (FindWrite(window.Hold, address, size, out buffer, out var write))
            {
                window.HostManaged++;
                Hazard(window, "hle_write_over_hold_write", address, size, buffer!, write);
            }
        }
    }

    public void NoteOpProgram(ulong hash)
    {
        lock (_gate)
        {
            if (!_opPrograms.Contains(hash))
            {
                _opPrograms.Add(hash);
            }
        }
    }

    public void NoteImage(ulong address, ulong size, bool written)
    {
        if (address == 0 || size == 0 || size > ulong.MaxValue - address)
        {
            return;
        }

        lock (_gate)
        {
            var access = new Access(address, size, KindImage, true, false, _open.OpPrograms.Count, 0);
            (written ? _open.Writes : _open.Reads).Add(access);
        }
    }

    public void EndOp()
    {
        lock (_gate)
        {
            _open.OpPrograms.Add(_opPrograms.ToArray());
            _opPrograms.Clear();
        }
    }

    /// <summary>The worker committed <paramref name="serial"/> (<paramref name="present"/>: it holds a flip).</summary>
    public void OnCommit(ulong serial, bool present)
    {
        var now = _clock();
        lock (_gate)
        {
            var buffer = _open;
            buffer.Serial = serial;
            buffer.Present = present;
            // A write program noted without an op (a copy, a label) keeps program 0; reads keep their op index.
            _open = new Buffer();
            _history.Add(buffer);
            if (_history.Count > HistoryBuffers)
            {
                _history.RemoveRange(0, _history.Count - HistoryBuffers);
            }

            var paused = _lastCommitTicks != 0 && now - _lastCommitTicks > _gapTicks;
            _lastCommitTicks = now;
            if (_collecting is { } collecting && !collecting.PostClosed)
            {
                if (present || paused || collecting.Post.Count >= MaxPostBuffers)
                {
                    ClosePost(collecting);
                }
                else
                {
                    if (collecting.Post.Count == 0)
                    {
                        collecting.CompletedAtFirstPost = Volatile.Read(ref _completed);
                    }

                    collecting.Post.Add(buffer);
                }
            }

            if (present)
            {
                var frame = new Frame
                {
                    Index = _frameCount++,
                    Present = serial,
                    PreviousPresent = _lastPresent,
                    Seconds = (now - _startTicks) / (double)Stopwatch.Frequency,
                };
                frame.Sampled = now - _startTicks >= _afterTicks && frame.Index % _sampleEvery == 0;
                _lastPresent = serial;
                _collecting = frame;
                if (frame.Sampled)
                {
                    _frames.Add(frame);
                    if (_frames.Count > 8)
                    {
                        _frames.RemoveAt(0);
                    }
                }
            }

            ExpireWindowLocked(now);
        }
    }

    /// <summary>The GPU completed every serial up to <paramref name="serial"/> (before its completion work runs).</summary>
    public void OnCompleted(ulong serial)
    {
        if (serial <= Volatile.Read(ref _completed))
        {
            return;
        }

        Volatile.Write(ref _completed, serial);
        var now = _clock();
        var armed = false;
        lock (_gate)
        {
            ExpireWindowLocked(now);
            Frame? candidate = null;
            foreach (var frame in _frames)
            {
                if (!frame.Armed && serial >= frame.Present)
                {
                    if (candidate is not null)
                    {
                        // A newer present completed too: the older frame's moment to arm has passed.
                        candidate.Armed = true;
                        _staleSkipped++;
                    }

                    candidate = frame;
                }
            }

            if (candidate is not null)
            {
                if (_window is null)
                {
                    armed = Arm(candidate, now);
                }
                else
                {
                    // Its present completed while another window was open: skipped, not armed late.
                    candidate.Armed = true;
                    _staleSkipped++;
                }
            }
        }

        if (armed)
        {
            FrameOverlapDiagnostic.ProtectionBarrier?.Invoke();
        }
    }

    // ---- (A) ordering of the post buffers against the hold set ------------------------------

    private void ClosePost(Frame frame)
    {
        frame.PostClosed = true;
        if (frame.Sampled && !frame.Analysed)
        {
            frame.Analysed = true;
            Analyse(frame);
        }
    }

    private List<Buffer> HoldSetOf(Frame frame)
    {
        var completed = frame.CompletedAtFirstPost == ulong.MaxValue ? Volatile.Read(ref _completed) : frame.CompletedAtFirstPost;
        var hold = new List<Buffer>();
        foreach (var buffer in _history)
        {
            if (buffer.Serial > completed && buffer.Serial <= frame.Present)
            {
                hold.Add(buffer);
            }
        }

        return hold;
    }

    private void Analyse(Frame frame)
    {
        frame.Hold = HoldSetOf(frame);
        var holdFirst = frame.Hold.Count > 0 ? frame.Hold[0].Serial : frame.Present + 1;
        var counts = new long[ClassNames.Length];
        long reads = 0, war = 0, waw = 0, unboundedHold = 0;
        foreach (var hold in frame.Hold)
        {
            if (hold.Unbounded)
            {
                unboundedHold++;
            }
        }

        for (var k = 0; k < frame.Post.Count; k++)
        {
            var post = frame.Post[k];
            foreach (var read in post.Reads)
            {
                reads++;
                var (cls, writerBuffer, writer) = LastWriter(frame, k, read, holdFirst);
                counts[cls]++;
                var key = (k + 1, post.ProgramOf(read.Op), read.Kind, read.Image);
                if (!_readTable.TryGetValue(key, out var row))
                {
                    row = new long[ClassNames.Length];
                    _readTable[key] = row;
                }

                row[cls]++;
                if (cls == ClassHold || !_readExample.ContainsKey(key))
                {
                    _readExample[key] = (read.Address, read.Size, writer.Program != 0 ? writer.Program : writerBuffer?.ProgramOf(writer.Op) ?? 0,
                        writerBuffer is null ? long.MinValue : (long)writerBuffer.Serial - (long)frame.Present);
                }

                if (cls == ClassHold && !read.Staged)
                {
                    Detail(frame, $"A read_of_hold_write post=P+{k + 1} op={read.Op} reader_prog={post.ProgramOf(read.Op):X16} " +
                        $"kind={KindName(read)} range=0x{read.Address:X}+0x{read.Size:X} writer=P{(long)writerBuffer!.Serial - (long)frame.Present:+0;-0} " +
                        $"writer_op={writer.Op} writer_kind={KindName(writer, write: true)} writer_prog={(writer.Program != 0 ? writer.Program : writerBuffer.ProgramOf(writer.Op)):X16}");
                }
            }

            foreach (var write in post.Writes)
            {
                if (FindRead(frame.Hold, write.Address, write.Size, out var holdBuffer, out var holdRead))
                {
                    war++;
                    Count($"A war post=P+{k + 1} writer_prog={post.ProgramOf(write.Op):X16} hold_reader_prog={holdBuffer!.ProgramOf(holdRead.Op):X16} kind={KindName(holdRead)}");
                    Detail(frame, $"A hold_reads_post_write post=P+{k + 1} op={write.Op} range=0x{write.Address:X}+0x{write.Size:X} kind={KindName(write, write: true)} " +
                        $"hold=P{(long)holdBuffer.Serial - (long)frame.Present:+0;-0} hold_op={holdRead.Op} hold_kind={KindName(holdRead)}");
                }

                if (FindWrite(frame.Hold, write.Address, write.Size, out holdBuffer, out var holdWrite))
                {
                    waw++;
                    Count($"A waw post=P+{k + 1} writer_prog={post.ProgramOf(write.Op):X16} hold_writer_prog={holdBuffer!.ProgramOf(holdWrite.Op):X16} kind={KindName(holdWrite, write: true)}");
                    Detail(frame, $"A hold_writes_post_write post=P+{k + 1} op={write.Op} range=0x{write.Address:X}+0x{write.Size:X} kind={KindName(write, write: true)} " +
                        $"hold=P{(long)holdBuffer.Serial - (long)frame.Present:+0;-0} hold_op={holdWrite.Op} hold_kind={KindName(holdWrite, write: true)}");
                }
            }
        }

        var line = new StringBuilder();
        line.Append(CultureInfo.InvariantCulture,
            $"[HOLD-CENSUS] A frame={frame.Index} t={frame.Seconds:F1} P={frame.Present} completed_at_post1={frame.CompletedAtFirstPost} " +
            $"hold=P{(long)holdFirst - (long)frame.Present:+0;-0}..P ({frame.Hold.Count}) post={frame.Post.Count} post_ops=");
        foreach (var post in frame.Post)
        {
            line.Append(CultureInfo.InvariantCulture, $"{post.OpPrograms.Count}/{post.Reads.Count}r/{post.Writes.Count}w ");
        }

        line.Append(CultureInfo.InvariantCulture, $"reads={reads}");
        for (var i = 0; i < counts.Length; i++)
        {
            line.Append(CultureInfo.InvariantCulture, $" {ClassNames[i]}={counts[i]}");
        }

        line.Append(CultureInfo.InvariantCulture, $" war={war} waw={waw} unbounded_hold={unboundedHold} unbounded_post={frame.Post.Count(b => b.Unbounded)}");
        Output(line.ToString());
        if (++_sampledFrames % 32 == 0)
        {
            DumpTables();
        }
    }

    private (int Class, Buffer? Buffer, Access Writer) LastWriter(Frame frame, int postIndex, Access read, ulong holdFirst)
    {
        var post = frame.Post[postIndex];
        for (var i = post.Writes.Count - 1; i >= 0; i--)
        {
            var write = post.Writes[i];
            if (write.Op < read.Op && Overlaps(write, read.Address, read.Size))
            {
                return (ClassSame, post, write);
            }
        }

        for (var k = postIndex - 1; k >= 0; k--)
        {
            if (FindLastWrite(frame.Post[k], read.Address, read.Size, out var write))
            {
                return (ClassPost, frame.Post[k], write);
            }
        }

        for (var i = _history.Count - 1; i >= 0; i--)
        {
            var buffer = _history[i];
            if (buffer.Serial > frame.Present)
            {
                continue;
            }

            if (FindLastWrite(buffer, read.Address, read.Size, out var write))
            {
                var cls = buffer.Serial >= holdFirst ? ClassHold : buffer.Serial > frame.PreviousPresent ? ClassFront : ClassOlder;
                return (cls, buffer, write);
            }
        }

        return (ClassNone, null, default);
    }

    private static bool Overlaps(Access access, ulong address, ulong size) =>
        access.Address < address + size && address < access.Address + access.Size;

    private static bool FindLastWrite(Buffer buffer, ulong address, ulong size, out Access write)
    {
        for (var i = buffer.Writes.Count - 1; i >= 0; i--)
        {
            if (Overlaps(buffer.Writes[i], address, size))
            {
                write = buffer.Writes[i];
                return true;
            }
        }

        write = default;
        return false;
    }

    private static bool FindWrite(List<Buffer> buffers, ulong address, ulong size, out Buffer? buffer, out Access write)
    {
        for (var b = buffers.Count - 1; b >= 0; b--)
        {
            if (FindLastWrite(buffers[b], address, size, out write))
            {
                buffer = buffers[b];
                return true;
            }
        }

        buffer = null;
        write = default;
        return false;
    }

    private static bool FindRead(List<Buffer> buffers, ulong address, ulong size, out Buffer? buffer, out Access read)
    {
        for (var b = buffers.Count - 1; b >= 0; b--)
        {
            foreach (var candidate in buffers[b].Reads)
            {
                if (!candidate.Staged && Overlaps(candidate, address, size))
                {
                    buffer = buffers[b];
                    read = candidate;
                    return true;
                }
            }
        }

        buffer = null;
        read = default;
        return false;
    }

    // ---- (B) the guest and the host in the hold window ------------------------------------

    private const byte ReadWatch = 1, WriteWatch = 2;

    private const int MaxRetriesPerPage = 256;
    private readonly Dictionary<ulong, int> _released = new();
    private bool _anyReleased;
    private long _lateFaults, _staleSkipped;

    private void Release(ulong page)
    {
        _released[page] = 0;
        Volatile.Write(ref _anyReleased, true);
    }

    private bool Arm(Frame frame, long now)
    {
        frame.Armed = true;
        // Late faults of the previous window (hundreds of milliseconds ago) are over.
        _released.Clear();
        Volatile.Write(ref _anyReleased, false);
        if (frame.Hold.Count == 0)
        {
            frame.Hold = HoldSetOf(frame);
        }

        frame.ArmTicks = now;
        frame.DeadlineTicks = now + _windowTicks;
        _window = frame;
        if (_watches is null)
        {
            return false;
        }

        var masks = new Dictionary<(ulong, bool), PageMask>();
        var pages = 0;
        foreach (var buffer in frame.Hold)
        {
            foreach (var write in buffer.Writes)
            {
                if (write.Size > HugeRangeBytes)
                {
                    frame.HugeRanges++;
                    continue;
                }

                for (var page = write.Address & ~(PageBytes - 1); page < write.Address + write.Size && pages < _maxPages; page += PageBytes)
                {
                    _pages.TryGetValue(page, out var flags);
                    if ((flags & ReadWatch) != 0)
                    {
                        continue;
                    }

                    if (_armReads && !_watches.IsReadWatched(page))
                    {
                        _pages[page] = (byte)(flags | ReadWatch);
                        SetMask(masks, page, reads: true);
                        frame.ArmedRead++;
                        pages++;
                    }
                    else if (flags == 0)
                    {
                        frame.SkippedRead++;
                        _pages[page] = WriteWatch;
                        SetMask(masks, page, reads: false);
                        frame.ArmedWrite++;
                        pages++;
                    }
                }
            }
        }

        foreach (var buffer in frame.Hold)
        {
            foreach (var read in buffer.Reads)
            {
                if (read.Staged)
                {
                    continue;
                }

                if (read.Size > HugeRangeBytes)
                {
                    frame.HugeRanges++;
                    continue;
                }

                for (var page = read.Address & ~(PageBytes - 1); page < read.Address + read.Size && pages < _maxPages; page += PageBytes)
                {
                    if (!_pages.ContainsKey(page))
                    {
                        _pages[page] = WriteWatch;
                        SetMask(masks, page, reads: false);
                        frame.ArmedWrite++;
                        pages++;
                    }
                }
            }
        }

        Apply(masks, add: true);
        return true;
    }

    private void ExpireWindowLocked(long now)
    {
        if (_window is { } window && now >= window.DeadlineTicks)
        {
            Disarm(window);
        }
    }

    private void Disarm(Frame frame)
    {
        frame.Disarmed = true;
        _window = null;
        _frames.Remove(frame);
        if (_watches is not null && _pages.Count > 0)
        {
            var masks = new Dictionary<(ulong, bool), PageMask>();
            foreach (var pair in _pages)
            {
                if ((pair.Value & ReadWatch) != 0)
                {
                    SetMask(masks, pair.Key, reads: true);
                }

                if ((pair.Value & WriteWatch) != 0)
                {
                    SetMask(masks, pair.Key, reads: false);
                }

                Release(pair.Key);
            }

            Apply(masks, add: false);
            _pages.Clear();
        }

        frame.HazardMs.Sort();
        Output(string.Create(CultureInfo.InvariantCulture,
            $"[HOLD-CENSUS] B frame={frame.Index} t={frame.Seconds:F1} P={frame.Present} hold={frame.Hold.Count} " +
            $"armed_read={frame.ArmedRead} armed_write={frame.ArmedWrite} skipped_read={frame.SkippedRead} huge={frame.HugeRanges} " +
            $"load_label={frame.LoadLabel} load_data={frame.LoadData} load_neighbour={frame.LoadNeighbour} " +
            $"store_into_hold_read={frame.StoreRead} store_into_hold_write={frame.StoreWrite} store_neighbour={frame.StoreNeighbour} " +
            $"other_faults_load={frame.LoadAnyOther} other_faults_store={frame.StoreAnyOther} " +
            $"host_staged={frame.HostStaged} host_cp_write={frame.HostCpWrite} host_cp_write_into_read={frame.HostCpWriteRead} hle_writes={frame.HostManaged} " +
            $"late_faults={_lateFaults} stale_skipped={_staleSkipped} hazard_ms={string.Join(',', frame.HazardMs.Select(ms => ms.ToString("F1", CultureInfo.InvariantCulture)))}"));
    }

    /// <summary>
    /// Any guest access fault (the census sees every one while a window is open). True when the page was the census's
    /// own watch, now let go; <paramref name="stillBlocked"/> then says another watcher still stops the access.
    /// </summary>
    public bool TryHandleFault(FaultKind kind, ulong address, out bool stillBlocked)
    {
        stillBlocked = false;
        if (Volatile.Read(ref _window) is null && !Volatile.Read(ref _anyReleased))
        {
            return false;
        }

        var now = _clock();
        lock (_gate)
        {
            var page = address & ~(PageBytes - 1);
            var ours = _pages.TryGetValue(page, out var flags) &&
                (kind == FaultKind.Read ? (flags & ReadWatch) != 0 : flags != 0);
            if (!ours)
            {
                // A page the census let go (another thread's fault, or the window closed) whose access met the
                // protection the watch had: once the release is applied it goes through, so it is retried.
                if (_released.TryGetValue(page, out var retries) && !_watches!.StillBlocks(page, kind))
                {
                    if (retries < MaxRetriesPerPage)
                    {
                        _released[page] = retries + 1;
                        _lateFaults++;
                        return true;
                    }

                    Output($"[HOLD-CENSUS][WARN] page 0x{page:X}: {MaxRetriesPerPage} retries answered since it was released, declining the fault");
                }

                if (_window is { } open)
                {
                    AttributeFault(open, kind, address, ours: false, now);
                }

                return false;
            }

            AttributeFault(_window!, kind, address, ours: true, now);

            var masks = new Dictionary<(ulong, bool), PageMask>();
            if ((flags & ReadWatch) != 0)
            {
                SetMask(masks, page, reads: true);
            }

            if ((flags & WriteWatch) != 0)
            {
                SetMask(masks, page, reads: false);
            }

            _pages.Remove(page);
            Release(page);
            Apply(masks, add: false);
            stillBlocked = _watches!.StillBlocks(page, kind);
            return true;
        }
    }

    private void AttributeFault(Frame window, FaultKind kind, ulong address, bool ours, long now)
    {
        var ms = (now - window.ArmTicks) * 1000.0 / Stopwatch.Frequency;
        if (kind == FaultKind.Read)
        {
            if (FindWrite(window.Hold, address, 1, out var buffer, out var write))
            {
                var label = !write.Image && (OverlapWrite)write.Kind is OverlapWrite.EopLabel or OverlapWrite.EopDestination or OverlapWrite.EopGpuValued or OverlapWrite.CpWrite;
                if (label)
                {
                    window.LoadLabel++;
                    Count($"B load_label origin={OriginName(write.Kind)}");
                }
                else
                {
                    window.LoadData++;
                    window.HazardMs.Add(ms);
                    Hazard(window, $"guest_load_of_hold_write ms={ms:F2} own_watch={(ours ? 1 : 0)} writer_kind={KindName(write, write: true)} writer_prog={(write.Program != 0 ? write.Program : buffer!.ProgramOf(write.Op)):X16}",
                        address, 1, buffer!, write);
                }
            }
            else if (ours)
            {
                window.LoadNeighbour++;
            }
            else
            {
                window.LoadAnyOther++;
            }

            return;
        }

        if (FindRead(window.Hold, address, 1, out var readBuffer, out var read))
        {
            window.StoreRead++;
            window.HazardMs.Add(ms);
            Hazard(window, $"guest_store_into_hold_read ms={ms:F2} own_watch={(ours ? 1 : 0)} reader_kind={KindName(read)} reader_prog={readBuffer!.ProgramOf(read.Op):X16}",
                address, 1, readBuffer, read);
        }
        else if (FindWrite(window.Hold, address, 1, out var writeBuffer, out var write))
        {
            window.StoreWrite++;
            window.HazardMs.Add(ms);
            Hazard(window, $"guest_store_into_hold_write ms={ms:F2} own_watch={(ours ? 1 : 0)} writer_kind={KindName(write, write: true)}",
                address, 1, writeBuffer!, write);
        }
        else if (ours)
        {
            window.StoreNeighbour++;
        }
        else
        {
            window.StoreAnyOther++;
        }
    }

    // ---- output --------------------------------------------------------------------------

    private void Hazard(Frame frame, string what, ulong address, ulong size, Buffer buffer, Access access)
    {
        var shortWhat = what.Split(' ')[0];
        Count($"B {shortWhat} kind={KindName(access, write: buffer.Writes.Contains(access))} " +
            $"hold=P{(long)buffer.Serial - (long)frame.Present:+0;-0}");
        Detail(frame, $"B {what} at=0x{address:X}+0x{size:X} range=0x{access.Address:X}+0x{access.Size:X} " +
            $"hold=P{(long)buffer.Serial - (long)frame.Present:+0;-0} op={access.Op}");
    }

    private void Count(string key) => _hazardTable[key] = _hazardTable.GetValueOrDefault(key) + 1;

    private readonly HashSet<string> _detailKeys = new();

    private void Detail(Frame frame, string text)
    {
        // Each distinct finding once (addresses, ops and times aside), within the budget.
        var key = System.Text.RegularExpressions.Regex.Replace(text, @"0x[0-9A-F]+\+0x[0-9A-F]+|op=\d+|ms=[\d.]+|at=\S+", "#");
        if (_details < DetailBudget && _detailKeys.Add(key))
        {
            _details++;
            Output($"[HOLD-CENSUS] detail frame={frame.Index} t={frame.Seconds:F1} {text}");
        }
    }

    private void DumpTables()
    {
        Output($"[HOLD-CENSUS] table sampled_frames={_sampledFrames} (A) post reads by reader program and last-writer class:");
        foreach (var pair in _readTable.OrderBy(p => p.Key.Post).ThenByDescending(p => p.Value.Sum()))
        {
            var example = _readExample[pair.Key];
            var row = new StringBuilder();
            row.Append(CultureInfo.InvariantCulture,
                $"[HOLD-CENSUS] table A post=P+{pair.Key.Post} reader_prog={pair.Key.Program:X16} kind={(pair.Key.Image ? "image" : OverlapTagName(pair.Key.Kind))}");
            for (var i = 0; i < ClassNames.Length; i++)
            {
                if (pair.Value[i] != 0)
                {
                    row.Append(CultureInfo.InvariantCulture, $" {ClassNames[i]}={pair.Value[i]}");
                }
            }

            row.Append(CultureInfo.InvariantCulture, $" e.g. 0x{example.Address:X}+0x{example.Size:X}");
            if (example.Offset != long.MinValue)
            {
                row.Append(CultureInfo.InvariantCulture, $" writer=P{example.Offset:+0;-0} writer_prog={example.Writer:X16}");
            }

            Output(row.ToString());
        }

        foreach (var pair in _hazardTable.OrderByDescending(p => p.Value))
        {
            Output($"[HOLD-CENSUS] table count={pair.Value} {pair.Key}");
        }
    }

    private static string OverlapTagName(byte tag) =>
        tag < InFlightOverlapTracker.TagNames.Length ? InFlightOverlapTracker.TagNames[tag] : tag.ToString(CultureInfo.InvariantCulture);

    private static readonly string[] Origins =
        ["storage", "binding", "device_address", "fill", "copy", "writeback", "eop_label", "unbounded", "cp_write", "eop_dest", "eop_gpu_valued"];

    private static string OriginName(byte origin) =>
        origin == KindImage ? "image" : origin < Origins.Length ? Origins[origin] : origin.ToString(CultureInfo.InvariantCulture);

    private static string KindName(Access access, bool write = false) =>
        access.Image ? (write ? "image_target" : "image") : write ? OriginName(access.Kind) : (access.Staged ? "staged_" : string.Empty) + OverlapTagName(access.Kind);

    private static void SetMask(Dictionary<(ulong, bool), PageMask> masks, ulong page, bool reads)
    {
        var key = (page & ~(TrackerLayout.BlockBytes - 1), reads);
        masks.TryGetValue(key, out var mask);
        mask.Set((int)((page & (TrackerLayout.BlockBytes - 1)) / PageBytes));
        masks[key] = mask;
    }

    private void Apply(Dictionary<(ulong, bool), PageMask> masks, bool add)
    {
        foreach (var pair in masks)
        {
            var mask = pair.Value;
            if (add)
            {
                _watches!.Add(pair.Key.Item1, mask, pair.Key.Item2);
            }
            else
            {
                _watches!.Remove(pair.Key.Item1, mask, pair.Key.Item2);
            }
        }
    }
}
