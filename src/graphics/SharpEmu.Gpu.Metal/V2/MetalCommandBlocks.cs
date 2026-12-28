// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

// The memory a guest builds its graphics command buffers in, and which programs are known not to store there.
//
// A guest keeps everything it writes for a frame in one arena, and a program that stores into a part of it can bind all of it.
// The write record then covers the packets, register tables and constants of the submission that is running, and the stream's
// next read of any of them waits until the GPU has finished all it was given. The work behind that program is recorded with
// no lead: the GPU runs dry until enough of it is there again.
//
// Where such a program stores is known only to the GPU, so nothing proves that it leaves the commands alone. What is used
// here is that it did: while the host still waits, the blocks of command memory it waits for are compared before and after,
// and a program that changed nothing in them in ProofsNeeded waits is trusted. A whole binding of a trusted program does not count
// as a write over command memory (MetalGpuWriteRanges, Record.Apart); everywhere else it counts as before.
//
// The first answer that leaves such a write out keeps a copy of the block, taken before the answer is given, and the block is
// compared with it once the write has completed. Only a read that would have waited is answered so (MetalHostRead). Equal where anyone was answered: the bytes read since were the ones they would
// have waited for. Different in a word somebody was answered about by itself, and no other recorded write says why: what was
// recorded in between may have used old words. It is reported, and the programs that may have done it are waited for from then on.
//
// Most answers are for a whole line or page, of which a few words are read. A guest writes its next command buffer right behind
// the one the stream is in, often into the same line, so a difference there says neither that a word that was read changed nor
// that a program changed it. It is reported too, and takes the trust away until the program is proven again, by twice the waits
// each time. (An open-world title: refusing for good on the first of them, after ten minutes of play, cost a wait of 11 ms in
// every later frame.) So does a difference that may be the guest's own because the submission has completed by the time of the
// comparison. A difference in the rest of the block changed nothing anyone read; it only is no proof.
// (The packets of a submission are read from the copy made when it was submitted without asking any of this.)
//
// The packets of a submission's own buffer and of the ones it calls name the blocks, for as long as the submission runs:
// afterwards the guest may use the memory for anything. Blocks are entered by the thread that walks the stream and left on the
// worker, behind the last work of the submission. Any thread may ask.
//
// A second one of these stands for the memory programs read their constants from, elsewhere in the arena, with proofs and
// refusals of its own (MetalRenderHost.ConstantBlocks.cs). There the worker enters a block, and a program is trusted in places and
// not as such (ComparedBlocksOnly): over a page that ProofsNeeded waits behind it have found the same in every byte.
//
// All programs that bind the arena are suspects of a difference there, in every frame the same ones, and one of them made it or
// the guest did. A guest that keeps the records its programs fill in at one end of the arena and the constants of its frame at
// the other has such a difference now and then at the first end. It says nothing about the other: it is the block that has to be
// proven again behind each of them, by twice the waits, and that they are waited for in for good after MaxPlaceStrikes. (An
// open-world title: eight in one buffer of 150 KB during ten minutes of cutscenes had all seven programs refused everywhere, for
// a wait of 30 ms in each frame of play over constants 10 MB further on, which never changed.) Who was the only suspect did make
// what was read there, and is refused in that block at once; that says no more about the next one. (The same title: the one of
// the seven that fills in records at the first end kept the whole wait.) Everywhere is refused who was a suspect MaxStrikes
// times, or the only one in MaxSoleBlocks blocks: that program makes constants wherever it is.
internal sealed class MetalCommandBlocks(Func<ulong, byte[], bool> read)
{
    // Constants and tables lie in the naturally aligned block their packets are in (MetalRenderHost.ConstantReads.cs).
    public const int Shift = 17;
    public const int BlockBytes = 1 << Shift;

    private const ulong MaxBufferBlocks = 256;
    private const ulong MaxAskedBlocks = 4;
    private const int MaxWatched = 128;
    private const int MaxOtherWrites = 1024;
    private const int MaxReports = 32;
    private const int MaxProofsNeeded = 1 << 20;

    /// <summary>The passes with a changed word somebody had read that a program may be a suspect of (ComparedBlocksOnly).</summary>
    internal const int MaxStrikes = 16;

    /// <summary>The blocks in which it was the only suspect of one.</summary>
    internal const int MaxSoleBlocks = 4;

    /// <summary>The passes with one in one block, after which it is waited for there for good.</summary>
    internal const int MaxPlaceStrikes = 3;

    // Pairs of a program and a block it was seen to leave alone. Beyond this all without a strike are forgotten, and compared again.
    private const int MaxCompared = 1 << 16;

    // A line has as many words as an ulong has bits.
    private const int LineShift = 8;
    private const int LineBytes = 1 << LineShift;
    private const int LineCount = BlockBytes >> LineShift;

    // What is compared and left out for itself with ComparedBlocksOnly; a block has as many as an uint has bits.
    private const int PageShift = 12;
    private const int PageCount = BlockBytes >> PageShift;

    private sealed class Block(ulong index)
    {
        public readonly ulong Index = index;

        // The submissions with packets in it that have not ended (under _gate).
        public int Users;

        // The rest under the block's own lock. Before: its bytes when the first write still pending was left out, or waited for.
        public byte[]? Before;
        public ulong Serial;
        public ulong LastWriter;
        public ulong ArenaWrites;
        public readonly HashSet<ulong> Writers = [];

        // What somebody was answered about since the copy: the words of each 256-byte line asked about in part, and the lines
        // asked about whole (a line, page or granule question: which words of it are read is not known here).
        public readonly ulong[] AskedWords = new ulong[LineCount];
        public readonly ulong[] AskedLines = new ulong[LineCount >> 6];

        // Once its last submission has ended: the serial that lets the guest have it back.
        public ulong EndSerial = ulong.MaxValue;

        // Writes with a range of their own over it: they explain a difference. Serial 0 for one the host makes itself.
        public readonly List<(ulong Start, ulong End, ulong Serial)> Others = [];

        // The newest of those there was no room for; 0 for none.
        public ulong LostSerial;
    }

    private readonly object _gate = new();
    private readonly ConcurrentDictionary<ulong, Block> _blocks = new();
    private readonly Dictionary<(int Queue, ulong Submission), HashSet<ulong>> _submissions = [];
    private readonly List<Block> _watched = [];
    private readonly List<Block> _checking = [];
    private readonly ConcurrentBag<byte[]> _copies = [];
    private readonly byte[] _after = new byte[BlockBytes];
    private (int Queue, ulong Submission, ulong Start, ulong End) _entered;
    private int _count;
    private int _watchedCount;

    // The worker's alone.
    private readonly Dictionary<ulong, int> _proofs = [];
    private readonly HashSet<ulong> _trusted = [];
    private readonly HashSet<ulong> _refused = [];

    // The waits a program needs that was near a difference before; ProofsNeeded for the others.
    private readonly Dictionary<ulong, int> _needed = [];

    // What the waits behind a program found in the pages of a block (ComparedBlocksOnly).
    private sealed class ComparedPages
    {
        // A bit for each page that counts: the same in every byte in the comparisons it needs. Written by the worker, read by any thread.
        public uint Same;

        // The comparisons each page is still to be the same in, and those one that changes has to start with. The worker's.
        public readonly int[] Left = new int[PageCount];
        public int Needed;
        public int Strikes;

        public ComparedPages(int needed) => Restart(uint.MaxValue, needed);

        public bool Refused => Strikes >= MaxPlaceStrikes;

        public void Restart(uint pages, int needed)
        {
            Volatile.Write(ref Same, Same & ~pages);
            Needed = needed;
            for (var left = pages; left != 0; left &= left - 1)
            {
                Left[BitOperations.TrailingZeroCount(left)] = needed;
            }
        }
    }

    private readonly ConcurrentDictionary<(ulong Writer, ulong Block), ComparedPages> _compared = new();
    private long _changedPages, _placesRefused;

    // How often a program was a suspect of a changed word that somebody had read, and those that are in this pass of Check
    // (ComparedBlocksOnly): a guest that starts another scene changes several blocks at once.
    private readonly Dictionary<ulong, int> _strikes = [];
    private readonly HashSet<ulong> _struck = [];

    // The blocks a program was the only suspect in (ComparedBlocksOnly).
    private readonly Dictionary<ulong, HashSet<ulong>> _soleBlocks = [];

    // The programs whose whole bindings were recorded last: a difference may be the store of one recorded behind the copy.
    private readonly ulong[] _arenaWriters = new ulong[64];
    private ulong _arenaWrites;

    private long _copied, _same, _changed, _late, _unclear, _around, _nearby, _full, _ahead, _unread;
    private int _reports, _aroundReports, _nearbyReports, _unclearReports;

    /// <summary>What the report calls itself and the memory.</summary>
    public (string Tag, string Memory) Name { get; init; } = ("COMMANDS-APART", "command memory");

    /// <summary>
    /// A write is left out only over pages that <see cref="ProofsNeeded"/> waits have compared before, and that were the same in
    /// every byte each time: being trusted for one page says nothing about the next. Command memory is too short-lived for it.
    /// Every word of a question is taken for one that is read then: whoever asks about more must not count on such an answer.
    /// </summary>
    public bool ComparedBlocksOnly { get; init; }

    /// <summary>The compared waits that have to change nothing before a program is trusted. Tests set it.</summary>
    public int ProofsNeeded { get; set; } = 8;

    /// <summary>Tests: run between the look at whether pages count and the copy of their block.</summary>
    internal Action? BeforeCopy { get; init; }

    /// <summary>Called when a write is left out for the first time: the serial a wait here would have reached.</summary>
    public Action<ulong>? LeftOut { get; set; }

    /// <summary>Blocks that hold commands of a submission that has not ended.</summary>
    public int Count => Volatile.Read(ref _count);

    /// <summary>Compared blocks since the start: unchanged; changed; unchanged once the submission had ended; changed with no telling by what.</summary>
    public (long Same, long Changed, long Late, long Unclear) Checked => (_same, _changed, _late, _unclear);

    /// <summary>Compared blocks that changed in a line or page somebody was answered about as a whole.</summary>
    public long ChangedAround => _around;

    /// <summary>Blocks compared ahead of any read of them, and blocks that could not be read again to be compared.</summary>
    public (long Ahead, long Unread) CheckedApart => (_ahead, _unread);

    /// <summary>Whether writes of the program may be left out at all; with <see cref="ComparedBlocksOnly"/>, whether there is a place for it.</summary>
    public bool IsTrusted(ulong writer) => _trusted.Contains(writer);

    /// <summary>The packets [address, address + bytes) belong to a submission that runs.</summary>
    public void Enter(int queue, ulong submission, ulong address, ulong bytes)
    {
        if (address == 0 || bytes == 0 || address > ulong.MaxValue - bytes)
        {
            return;
        }

        lock (_gate)
        {
            // Each slice of a submission enters its buffer again.
            if (_entered == (queue, submission, address, address + bytes))
            {
                return;
            }

            if (!_submissions.TryGetValue((queue, submission), out var held))
            {
                _submissions[(queue, submission)] = held = [];
            }

            var first = address >> Shift;
            var last = Math.Min((address + bytes - 1) >> Shift, first + MaxBufferBlocks - 1);
            for (var index = first; index <= last; index++)
            {
                if (held.Add(index))
                {
                    _blocks.GetOrAdd(index, static at => new Block(at)).Users++;
                }
            }

            Volatile.Write(ref _count, _blocks.Count);
            _entered = (queue, submission, address, address + bytes);
        }
    }

    /// <summary>
    /// Everything of the queue's submissions up to this one is recorded, the last of it in <paramref name="serial"/>. True when
    /// blocks stopped being command memory: answers that left a write out over them do not hold any more.
    /// </summary>
    public bool Leave(int queue, ulong submission, ulong serial)
    {
        lock (_gate)
        {
            var left = false;
            foreach (var key in _submissions.Keys.Where(key => key.Queue == queue && key.Submission <= submission).ToArray())
            {
                foreach (var index in _submissions[key])
                {
                    if (_blocks.TryGetValue(index, out var block) && --block.Users == 0)
                    {
                        _ = _blocks.TryRemove(index, out _);
                        Volatile.Write(ref block.EndSerial, serial);
                        left = true;
                    }
                }

                _ = _submissions.Remove(key);
            }

            Volatile.Write(ref _count, _blocks.Count);
            _entered = default;
            return left;
        }
    }

    /// <summary>Whether all of [address, end) is command memory.</summary>
    public bool Holds(ulong address, ulong end)
    {
        if (Volatile.Read(ref _count) == 0 || (end - 1 >> Shift) - (address >> Shift) >= MaxAskedBlocks)
        {
            return false;
        }

        for (var index = address >> Shift; index <= end - 1 >> Shift; index++)
        {
            if (!_blocks.ContainsKey(index))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Whether [address, end) is command memory, which is then compared once the write has completed: from here on the bytes may
    /// be read. False when it is not, or no copy could be kept. <paramref name="waits"/>: the write is waited for, to judge the
    /// program by what it changes.
    /// </summary>
    public bool Watch(ulong address, ulong end, ulong writer, ulong serial, ulong completed, bool waits = false)
    {
        if (Volatile.Read(ref _count) == 0 || (end - 1 >> Shift) - (address >> Shift) >= MaxAskedBlocks)
        {
            return false;
        }

        for (var index = address >> Shift; index <= end - 1 >> Shift; index++)
        {
            var start = index << Shift;
            var (from, to) = (address > start ? (int)(address - start) : 0, (int)Math.Min(end - start, BlockBytes));
            if (!_blocks.TryGetValue(index, out var block) || !Watch(block, writer, serial, completed, waits, from, to))
            {
                return false;
            }

            // Before the caller reads: a comparison that misses these has seen the write complete.
            Ask(block, from, to);
        }

        return true;
    }

    /// <summary>A write that is waited for covers the block, which nobody has read yet: compared with it, it may be left out over it later.</summary>
    public void WatchAhead(ulong address, ulong writer, ulong serial, ulong completed)
    {
        if (_blocks.TryGetValue(address >> Shift, out var block))
        {
            _ = Watch(block, writer, serial, completed, waits: true, 0, BlockBytes);
        }
    }

    // The bytes [from, to) of the block. Whole lines of command memory are asked about by those who read a few words of them.
    private void Ask(Block block, int from, int to)
    {
        for (var line = from >> LineShift; line <= to - 1 >> LineShift; line++)
        {
            var first = Math.Max(from - (line << LineShift), 0);
            var end = Math.Min(to - (line << LineShift), LineBytes);
            var whole = first == 0 && end == LineBytes && !ComparedBlocksOnly;
            ref var asked = ref whole ? ref block.AskedLines[line >> 6] : ref block.AskedWords[line];
            var bits = whole ? 1ul << (line & 63) : ulong.MaxValue >> (63 - (end - 1 >> 2)) & ulong.MaxValue << (first >> 2);
            if ((Volatile.Read(ref asked) & bits) != bits)
            {
                _ = Interlocked.Or(ref asked, bits);
            }
        }
    }

    // Whether every page of [from, to) was compared behind the writer and counts.
    private bool IsCompared(Block block, ulong writer, int from, int to)
    {
        if (!_compared.TryGetValue((writer, block.Index), out var pages))
        {
            return false;
        }

        var asked = PagesOf(from, to);
        return (Volatile.Read(ref pages.Same) & asked) == asked;
    }

    private static uint PagesOf(int from, int to) =>
        uint.MaxValue >> (PageCount - 1 - (to - 1 >> PageShift)) & uint.MaxValue << (from >> PageShift);

    // On its own: a lambda over a parameter is made on entry, so here it was one for every question the shortcut answers.
    private static void ForgetLanded(List<(ulong Start, ulong End, ulong Serial)> writes, ulong completed) =>
        writes.RemoveAll(write => write.Serial <= completed);

    private bool Watch(Block block, ulong writer, ulong serial, ulong completed, bool waits, int from, int to)
    {
        if (ComparedBlocksOnly && !waits && !IsCompared(block, writer, from, to))
        {
            return false;
        }

        // Nearly every question is about a write the block is already watched for. LastWriter is written behind the rest.
        if (Volatile.Read(ref block.LastWriter) == writer && Volatile.Read(ref block.Serial) >= serial)
        {
            return true;
        }

        BeforeCopy?.Invoke();
        lock (block)
        {
            // Again: a comparison since then may have seen a page change.
            if (ComparedBlocksOnly && !waits && !IsCompared(block, writer, from, to))
            {
                return false;
            }

            if (block.Before is null)
            {
                if (Volatile.Read(ref _watchedCount) >= MaxWatched)
                {
                    Interlocked.Increment(ref _full);
                    return false;
                }

                if (!_copies.TryTake(out var copy))
                {
                    copy = GC.AllocateUninitializedArray<byte>(BlockBytes);
                }

                if (!read(block.Index << Shift, copy))
                {
                    _copies.Add(copy);
                    return false;
                }

                // Those that had landed are in the copy.
                ForgetLanded(block.Others, completed);
                block.LostSerial = block.LostSerial > completed ? block.LostSerial : 0;
                Array.Clear(block.AskedWords);
                Array.Clear(block.AskedLines);
                block.Before = copy;
                block.ArenaWrites = Volatile.Read(ref _arenaWrites);
                Interlocked.Increment(ref _copied);
                lock (_watched)
                {
                    _watched.Add(block);
                    Volatile.Write(ref _watchedCount, _watched.Count);
                }
            }

            _ = block.Writers.Add(writer);
            Volatile.Write(ref block.Serial, Math.Max(block.Serial, serial));
            // The shortcut above is for writes that may be left out: a wait's says nothing about that.
            Volatile.Write(ref block.LastWriter, waits && ComparedBlocksOnly ? 0 : writer);
        }

        LeftOut?.Invoke(serial);
        return true;
    }

    /// <summary>A write with a range of its own, recorded in <paramref name="serial"/>, or made by the host now (0). Before it lands.</summary>
    public void NoteWrite(ulong start, ulong end, ulong serial)
    {
        if (Volatile.Read(ref _count) == 0 && Volatile.Read(ref _watchedCount) == 0)
        {
            return;
        }

        if ((end - 1 >> Shift) - (start >> Shift) >= MaxBufferBlocks)
        {
            foreach (var block in _blocks.Values)
            {
                Add(block);
            }

            return;
        }

        for (var index = start >> Shift; index <= end - 1 >> Shift; index++)
        {
            if (_blocks.TryGetValue(index, out var block))
            {
                Add(block);
            }
        }

        void Add(Block block)
        {
            lock (block)
            {
                var others = block.Others;
                if (others.Count != 0 && others[^1] is var last && last.Start == start && last.End == end)
                {
                    others[^1] = (start, end, Math.Max(last.Serial, serial));
                    return;
                }

                if (others.Count == MaxOtherWrites)
                {
                    block.LostSerial = Math.Max(block.LostSerial, Math.Max(1, others.Max(static write => write.Serial)));
                    others.Clear();
                }

                others.Add((start, end, serial));
            }
        }
    }

    /// <summary>A whole binding of the program was recorded.</summary>
    public void NoteArenaWrite(ulong writer)
    {
        _arenaWriters[_arenaWrites % (ulong)_arenaWriters.Length] = writer;
        Volatile.Write(ref _arenaWrites, _arenaWrites + 1);
    }

    /// <summary>
    /// Compares the blocks whose writes have completed. Returns the programs that are not trusted any more, null when every
    /// answer given before still holds.
    /// </summary>
    public HashSet<ulong>? Check(Func<ulong> completedSerial)
    {
        if (Volatile.Read(ref _watchedCount) == 0)
        {
            return null;
        }

        var completed = completedSerial();
        _struck.Clear();
        _checking.Clear();
        lock (_watched)
        {
            _checking.AddRange(_watched);
        }

        HashSet<ulong>? lost = null;
        foreach (var block in _checking)
        {
            lock (block)
            {
                if (block.Before is not { } before || block.Serial > completed)
                {
                    continue;
                }

                var nearby = -1;
                var around = -1;
                var readable = read(block.Index << Shift, _after);
                var different = readable ? FirstUnexplained(block, before, out around, out nearby) : -1;
                // Asked again behind the read: with its submission complete the guest may have stored there meanwhile.
                var ended = Volatile.Read(ref block.EndSerial) <= completedSerial();
                var changed = ComparedBlocksOnly && (!readable || different >= 0 || around >= 0 || nearby >= 0) ? ChangedPages(block, before, readable) : 0;
                if (changed != 0 && NoteChanged(block, changed, readable))
                {
                    // Trusted as before, but answers that left it out over these pages do not hold any more.
                    lost ??= [];
                }

                if (!readable)
                {
                    // The guest took the memory away: nothing is known of what the write did there.
                    _unread++;
                }
                else if (block.AskedLines.AsSpan().IndexOfAnyExcept(0ul) < 0 && block.AskedWords.AsSpan().IndexOfAnyExcept(0ul) < 0)
                {
                    // Watched ahead of the reads: it says something about the block, and nothing about the program.
                    _ahead++;
                    if (!ended)
                    {
                        NoteCompared(block, changed);
                    }
                }
                else if (different < 0 && around < 0)
                {
                    _ = ended ? _late++ : _same++;
                    if (nearby >= 0)
                    {
                        NoteNearby(block, before, nearby);
                    }

                    if (!ended)
                    {
                        // Where places count, the page that changed says nothing about the others.
                        NoteCompared(block, changed);
                        if (nearby < 0)
                        {
                            Prove(block);
                        }
                    }
                }
                else if (ended || block.LostSerial != 0)
                {
                    _unclear++;
                    DoubtUnclear(block, before, different >= 0 ? different : around, lost ??= []);
                }
                else if (different < 0)
                {
                    _around++;
                    Doubt(block, before, around, lost ??= []);
                }
                else
                {
                    _changed++;
                    if (ComparedBlocksOnly)
                    {
                        Strike(block, before, different, lost ??= []);
                    }
                    else
                    {
                        Refuse(block, before, different, lost ??= []);
                    }
                }

                block.Before = null;
                Volatile.Write(ref block.LastWriter, 0);
                Volatile.Write(ref block.Serial, 0);
                block.Writers.Clear();
                _copies.Add(before);
                lock (_watched)
                {
                    _ = _watched.Remove(block);
                    Volatile.Write(ref _watchedCount, _watched.Count);
                }
            }
        }

        return lost;
    }

    // The first differing word no write with a range of its own covers that somebody was answered about, the first in a line
    // somebody was answered about whole (around), and the first anywhere else (nearby); -1 when there is none.
    private int FirstUnexplained(Block block, byte[] before, out int around, out int nearby)
    {
        around = nearby = -1;
        var start = block.Index << Shift;
        for (var at = 0; at < BlockBytes;)
        {
            var same = before.AsSpan(at).CommonPrefixLength(_after.AsSpan(at));
            at = (at + same) & ~3;
            if (at >= BlockBytes)
            {
                return -1;
            }

            var word = start + (ulong)at;
            var covered = CoveredTo(block, word);
            if (covered == word)
            {
                var line = at >> LineShift;
                var asked = block.AskedWords[line] >> (at >> 2 & 63);
                if ((asked & 1) != 0)
                {
                    return at;
                }

                if ((block.AskedLines[line >> 6] & (1ul << (line & 63))) != 0)
                {
                    around = around < 0 ? at : around;
                }
                else
                {
                    nearby = nearby < 0 ? at : nearby;
                }

                // To the line's next word somebody was answered about, or past the line.
                at = asked == 0 ? (line + 1) << LineShift : at + (BitOperations.TrailingZeroCount(asked) << 2);
                continue;
            }

            at = (int)Math.Min((covered - start + 3) & ~3ul, BlockBytes);
        }

        return -1;
    }

    // How far the writes with a range of their own explain a difference at the word: the word itself when none does.
    private static ulong CoveredTo(Block block, ulong word)
    {
        var covered = word;
        foreach (var write in block.Others)
        {
            if (write.Start < covered + sizeof(uint) && write.End > covered)
            {
                covered = Math.Max(covered, write.End);
            }
        }

        return covered;
    }

    // The pages with a difference no write with a range of its own covers; all of them when nothing could be read.
    private uint ChangedPages(Block block, byte[] before, bool readable)
    {
        if (!readable)
        {
            return uint.MaxValue;
        }

        var changed = 0u;
        var start = block.Index << Shift;
        for (var at = 0; at < BlockBytes;)
        {
            at = (at + before.AsSpan(at).CommonPrefixLength(_after.AsSpan(at))) & ~3;
            if (at >= BlockBytes)
            {
                break;
            }

            var covered = CoveredTo(block, start + (ulong)at);
            if (covered == start + (ulong)at)
            {
                changed |= 1u << (at >> PageShift);
                at = ((at >> PageShift) + 1) << PageShift;
            }
            else
            {
                at = (int)Math.Min(covered - start + 3 & ~3ul, BlockBytes);
            }
        }

        return changed;
    }

    // These pages do not count any more for anyone who may have changed them. True when one of them did.
    private bool NoteChanged(Block block, uint changed, bool readable)
    {
        var counted = false;
        _changedPages += readable ? BitOperations.PopCount(changed) : 0;
        foreach (var writer in Suspects(block))
        {
            if (_compared.TryGetValue((writer, block.Index), out var pages))
            {
                counted |= (pages.Same & changed) != 0;
                pages.Restart(changed, pages.Needed);
            }
        }

        return counted;
    }

    // Who is trusted stays so: what was read is right. Nobody comes to be trusted by it, and starts again; where places count, in
    // that page alone (NoteChanged).
    private void NoteNearby(Block block, byte[] before, int at)
    {
        _nearby++;
        foreach (var writer in block.Writers)
        {
            if (!_trusted.Contains(writer))
            {
                _ = _proofs.Remove(writer);
            }
        }

        if (_nearbyReports++ < MaxReports / 4)
        {
            Report("changed where nothing was read", block, before, at, block.Writers,
                ComparedBlocksOnly ? "they are waited for in that page." : "none of them comes to be trusted by this comparison.");
        }
    }

    private void Report(string what, Block block, byte[] before, int at, HashSet<ulong> writers, string then)
    {
        var bytes = Math.Min(16, BlockBytes - at);
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[METAL-V2][{Name.Tag}] {Name.Memory} {what} behind a write over all of its arena: address=0x{(block.Index << Shift) + (ulong)at:X16} ") +
            $"before={Convert.ToHexString(before.AsSpan(at, bytes))} after={Convert.ToHexString(_after.AsSpan(at, bytes))} serial={block.Serial} " +
            $"writers=[{string.Join(',', writers.Select(static writer => $"0x{writer:X16}"))}]: {then}");
    }

    // The pages that did not change were the same in every byte behind those that were waited for.
    private void NoteCompared(Block block, uint changed)
    {
        if (!ComparedBlocksOnly)
        {
            return;
        }

        if (_compared.Count >= MaxCompared)
        {
            foreach (var pair in _compared)
            {
                _ = pair.Value.Strikes == 0 && _compared.TryRemove(pair.Key, out _);
            }
        }

        foreach (var writer in block.Writers)
        {
            var pages = PagesBehind(writer, block);
            if (pages.Refused || _refused.Contains(writer))
            {
                continue;
            }

            var same = 0u;
            for (var waits = ~changed & ~pages.Same; waits != 0; waits &= waits - 1)
            {
                var page = BitOperations.TrailingZeroCount(waits);
                same |= --pages.Left[page] <= 0 ? 1u << page : 0;
            }

            if (same != 0)
            {
                Volatile.Write(ref pages.Same, pages.Same | same);
                _ = _trusted.Add(writer);
            }
        }
    }

    private ComparedPages PagesBehind(ulong writer, Block block) =>
        _compared.GetOrAdd((writer, block.Index), static (_, needed) => new ComparedPages(needed), ProofsNeeded);

    private void Prove(Block block)
    {
        if (ComparedBlocksOnly)
        {
            return;
        }

        foreach (var writer in block.Writers)
        {
            if (_refused.Contains(writer))
            {
                continue;
            }

            var proofs = _proofs.GetValueOrDefault(writer) + 1;
            _proofs[writer] = proofs;
            if (proofs >= _needed.GetValueOrDefault(writer, ProofsNeeded))
            {
                _ = _trusted.Add(writer);
            }
        }
    }

    // Those the block was watched for, and those recorded behind the copy.
    private HashSet<ulong> Suspects(Block block)
    {
        var writers = new HashSet<ulong>(block.Writers);
        var recorded = _arenaWrites - block.ArenaWrites;
        for (var back = 1ul; back <= Math.Min(recorded, (ulong)_arenaWriters.Length); back++)
        {
            _ = writers.Add(_arenaWriters[(_arenaWrites - back) % (ulong)_arenaWriters.Length]);
        }

        return writers;
    }

    // One of them stored there, or something else did: the guest, once the submission was complete, or a write there was no
    // room to keep. They have to be waited for and proven again, by twice the waits each time. A wait inside the submission can
    // tell: a program that stores there now and then does it in one of them before long, and is refused; a guest does not.
    private void DoubtUnclear(Block block, byte[] before, int at, HashSet<ulong> lost)
    {
        var writers = Suspects(block);
        int needed;
        if (ComparedBlocksOnly)
        {
            needed = writers.Max(writer => DoubtPlace(block, writer, lost).Needed);
        }
        else
        {
            NeedTwice(writers);
            Doubt(block, lost);
            needed = writers.Max(writer => _needed[writer]);
        }

        if (_unclearReports++ < MaxReports)
        {
            Report("changed, by the program or by what came after its submission,", block, before, at, writers,
                "what was recorded since a trusted one may have used the old words; each is waited for until it has been proven again, " +
                $"by up to {needed} waits.");
        }
    }

    // What is pending of the program counts everywhere, and in this block all of its writes do, until twice the waits have
    // compared each page again.
    private ComparedPages DoubtPlace(Block block, ulong writer, HashSet<ulong> lost)
    {
        var pages = PagesBehind(writer, block);
        pages.Restart(uint.MaxValue, Math.Min(pages.Needed * 2, MaxProofsNeeded));
        _ = lost.Add(writer);
        return pages;
    }

    private void NeedTwice(HashSet<ulong> writers)
    {
        foreach (var writer in writers)
        {
            _needed[writer] = Math.Min(_needed.GetValueOrDefault(writer, ProofsNeeded) * 2, MaxProofsNeeded);
        }
    }

    // They have to be waited for and proven again.
    private void Doubt(Block block, HashSet<ulong> lost)
    {
        foreach (var writer in Suspects(block))
        {
            _ = _proofs.Remove(writer);
            if (_trusted.Remove(writer))
            {
                _ = lost.Add(writer);
            }
        }
    }

    // The difference is in a line that was answered about, not known to be in a word that was read.
    private void Doubt(Block block, byte[] before, int at, HashSet<ulong> lost)
    {
        var writers = Suspects(block);
        NeedTwice(writers);
        Doubt(block, lost);
        if (_aroundReports++ < MaxReports)
        {
            Report("changed next to what was read", block, before, at, writers,
                $"each is waited for until it has been proven again, by up to {writers.Max(writer => _needed[writer])} waits.");
        }
    }

    // A word somebody had read did change. (See the type's remarks.)
    private void Strike(Block block, byte[] before, int at, HashSet<ulong> lost)
    {
        var writers = Suspects(block);
        var (needed, refusedHere) = (0, 0);
        var soleBlocks = 0;
        if (writers.Count == 1)
        {
            var blocks = CollectionsMarshal.GetValueRefOrAddDefault(_soleBlocks, writers.First(), out _) ??= [];
            _ = blocks.Add(block.Index);
            soleBlocks = blocks.Count;
        }

        foreach (var writer in writers)
        {
            if (_struck.Add(writer))
            {
                _strikes[writer] = _strikes.GetValueOrDefault(writer) + 1;
            }

            if (_strikes[writer] >= MaxStrikes || soleBlocks >= MaxSoleBlocks)
            {
                _ = _refused.Add(writer);
                _ = _trusted.Remove(writer);
            }

            var pages = DoubtPlace(block, writer, lost);
            var refusedBefore = pages.Refused;
            pages.Strikes = writers.Count == 1 ? Math.Max(pages.Strikes + 1, MaxPlaceStrikes) : pages.Strikes + 1;
            _placesRefused += pages.Refused && !refusedBefore ? 1 : 0;
            needed = Math.Max(needed, pages.Needed);
            refusedHere += pages.Refused ? 1 : 0;
        }

        if (_reports++ < MaxReports)
        {
            Report("changed", block, before, at, writers, "what was recorded since they were left out here may have used the old words; " +
                $"each is waited for in this block until it has been proven again, by up to {needed} waits, " +
                $"{refusedHere} of {writers.Count} for good, {writers.Count(_refused.Contains)} everywhere.");
        }
    }

    /// <summary>For the report, of a program that is waited for over [address, end) all the same: why. The worker's.</summary>
    public string WhyWaited(ulong writer, ulong address, ulong end)
    {
        if (_refused.Contains(writer))
        {
            return "refused";
        }

        for (var index = address >> Shift; ComparedBlocksOnly && index <= end - 1 >> Shift; index++)
        {
            var start = index << Shift;
            if (_compared.TryGetValue((writer, index), out var pages) && pages.Refused)
            {
                return "place";
            }

            if (_blocks.TryGetValue(index, out var block) &&
                !IsCompared(block, writer, address > start ? (int)(address - start) : 0, (int)Math.Min(end - start, BlockBytes)))
            {
                return "proving";
            }
        }

        if (!_trusted.Contains(writer))
        {
            return "proving";
        }

        // The write was recorded before the program was trusted, or no copy could be kept.
        return "earlier";
    }

    /// <summary>For the report: what is thought of the program. The worker's.</summary>
    public string Describe(ulong writer)
    {
        var strikes = _strikes.GetValueOrDefault(writer);
        return $"{writer:X16}:" + (_refused.Contains(writer) ? "refused" : _trusted.Contains(writer) ? "trusted"
            : ComparedBlocksOnly ? "proving" : $"proving{_proofs.GetValueOrDefault(writer)}/{_needed.GetValueOrDefault(writer, ProofsNeeded)}") + (strikes == 0 ? string.Empty : $"*{strikes}");
    }

    private void Refuse(Block block, byte[] before, int at, HashSet<ulong> lost)
    {
        var writers = Suspects(block);
        foreach (var writer in writers)
        {
            _ = _refused.Add(writer);
            if (_trusted.Remove(writer))
            {
                _ = lost.Add(writer);
            }
        }

        if (_reports++ < MaxReports)
        {
            Report("changed", block, before, at, writers, lost.Count == 0
                ? "each is waited for from now on."
                : "each is waited for from now on; what was recorded since a trusted one may have used the old words.");
        }
    }

    /// <summary>For the report; the counts since the last one, then the programs now.</summary>
    public string TakeCounters()
    {
        return $"blocks={Count} watched={Volatile.Read(ref _watchedCount)} copied={Interlocked.Exchange(ref _copied, 0)} same_total={_same} changed_total={_changed} around_total={_around} " +
            $"nearby_total={_nearby} late_total={_late} unclear_total={_unclear} ahead_total={_ahead} unread_total={_unread} full={Interlocked.Exchange(ref _full, 0)} trusted={_trusted.Count} refused={_refused.Count}" +
            (ComparedBlocksOnly ? $" changed_pages={_changedPages} places={_compared.Count} places_refused={_placesRefused}" : $" proving={_proofs.Count - _trusted.Count}");
    }
}
