// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// What a resolution read of the pages and lines it found unowned (SHARPEMU_TAKE_EXACT_READS).
//
// Off the worker, a read is answered by its page when nothing owns a byte of the page, else by its 256-byte line, and the
// answer recorded is the page's or the line's: one test for many reads. The worker takes the resolution only while those
// answers hold and no GPU write recorded since the resolution began covers them, so a write anywhere in the page refused it,
// though the dispatch that wrote had its own buffer beside the constants the next one reads. The worker then resolved the
// program again: the same words, unowned at their own addresses, and the same result.
//
// So the parts read are noted beside the answer, a bit per 64th of the page (64 bytes) or line (a word), and when a write or
// an owner is found over the whole, the parts read are tested in its place, with the same tests. A read's own bytes are
// never left out: a part is noted before its bytes are used, a range answered by a test of itself is noted whole, and an
// answer without notes counts as read whole. What the worker would read now is what those tests ask about, at the same
// addresses, so a resolution they pass is the one it would make.
internal sealed partial class MetalRenderHost
{
    internal sealed partial class ConcurrentAssumptions
    {
        private struct Reads
        {
            public ConcurrentQuery Query;
            public ulong Address;
            public ulong Size;
            // Bit n: something in the n-th 64th of the range was read.
            public ulong Blocks;
        }

        private readonly List<Reads> _reads = new();

        // Beside each clean page and line of the rings, its entry in _reads.
        private readonly int[] _cleanPageReads = new int[8];
        private readonly int[] _lineReads = new int[8];

        // The entry of the page or line that answered IsOwnedRecorded's last test, or -1; the entry of WordLine's.
        public int LastReads = -1;
        public int WordLineReads = -1;

        // A take stood because the writes or owners over a page or line missed what was read of it.
        public bool TakenByReads;

        private void ResetReads()
        {
            _reads.Clear();
            LastReads = -1;
            WordLineReads = -1;
            TakenByReads = false;
        }

        private int AddReads(ConcurrentQuery query, ulong address, ulong size, ulong blocks)
        {
            _reads.Add(new Reads { Query = query, Address = address, Size = size, Blocks = blocks });
            return _reads.Count - 1;
        }

        public void NotePageRead(int slot, ulong address, ulong size) => NoteRead(LastReads = _cleanPageReads[slot], address, size);

        public void NoteLineRead(int slot, ulong address, ulong size) => NoteRead(LastReads = _lineReads[slot], address, size);

        // The range lies within the entry's.
        public void NoteRead(int entry, ulong address, ulong size)
        {
            ref var reads = ref CollectionsMarshal.AsSpan(_reads)[entry];
            var shift = BlockShift(reads.Size);
            var first = (int)((address - reads.Address) >> shift);
            var last = (int)((address + size - 1 - reads.Address) >> shift);
            reads.Blocks |= (ulong.MaxValue << first) & (ulong.MaxValue >> (63 - last));
        }

        // A run read out of pages the resolution holds clean (FillCopyLine), which it tested itself.
        public void NoteCleanPagesRead(ConcurrentQuery query, ulong address, ulong size)
        {
            for (var end = address + size; address < end;)
            {
                var page = address & ~(ConcurrentPageBytes - 1);
                var part = Math.Min(end, page + ConcurrentPageBytes) - address;
                NoteRead(_cleanPageReads[FindCleanPage(query, page)], address, part);
                address += part;
            }
        }

        private static int BlockShift(ulong size) => size == ConcurrentPageBytes ? 6 : 2;

        /// <summary>
        /// What was read of a page or line answered clean, over all its entries (it may have left the ring and been tested
        /// again); all of it for any other range.
        /// </summary>
        public ulong BlocksRead(ConcurrentQuery query, ulong address, ulong size, out int shift)
        {
            shift = BlockShift(size);
            ulong blocks = 0;
            var found = false;
            foreach (ref readonly var reads in CollectionsMarshal.AsSpan(_reads))
            {
                if (reads.Address == address && reads.Size == size && reads.Query == query)
                {
                    blocks |= reads.Blocks;
                    found = true;
                }
            }

            return found ? blocks : ulong.MaxValue;
        }
    }

    // The worker's, all of them.
    private long _takesKeptFromWrites;
    private long _takesKeptFromOwners;
    private readonly long[] _takeRefusals = new long[5];

    private enum TakeRefusal : byte
    {
        // A write recorded since covers bytes read; or a range the resolution found owned; or one read through a copy.
        Read,
        OwnedRange,
        Copied,
        // The bytes read are owned now (an image, an overlay, a pending write); or a range found owned is not any more.
        Owned,
        NowClean,
    }

    private static readonly string[] TakeRefusalNames = ["read", "owned_range", "copied", "owned", "now_clean"];

    private (TakeRefusal Kind, ulong Address, ulong Size) _lastTakeRefusal;

    private void NoteTakeRefusal(TakeRefusal kind, ulong address, ulong size) => _lastTakeRefusal = (kind, address, size);

    // Whether the GPU writes logged since the resolution began, one of which overlaps this range it found clean, all miss
    // what it read there. On the worker, which logs.
    private bool LoggedWritesMissReads(ConcurrentAssumptions assumptions, ConcurrentQuery query, ulong address, ulong size)
    {
        if (LiveSwitches.TakeExactReads.Value == 0)
        {
            return false;
        }

        var blocks = assumptions.BlocksRead(query, address, size, out var shift);
        if (blocks == ulong.MaxValue)
        {
            return false;
        }

        while (NextRun(ref blocks, shift, address, out var start, out var length))
        {
            if (_gpuWrites.LoggedWriteSince(assumptions.WriteLogVersion, start, length))
            {
                return false;
            }
        }

        _takesKeptFromWrites++;
        assumptions.TakenByReads = true;
        return true;
    }

    // The same for the owners a re-test found over a range the resolution found clean.
    private bool OwnersMissReads(ConcurrentAssumptions assumptions, ConcurrentQuery query, ulong address, ulong size, ConcurrentOwnerScope scope)
    {
        if (LiveSwitches.TakeExactReads.Value == 0)
        {
            return false;
        }

        var blocks = assumptions.BlocksRead(query, address, size, out var shift);
        if (blocks == ulong.MaxValue)
        {
            return false;
        }

        while (NextRun(ref blocks, shift, address, out var start, out var length))
        {
            scope.Count(OwnerTestCounter.Recheck);
            // The parts of a line are the words that were read, those of a page more than that (ReadOfAnswer).
            if (ConcurrentOwner(start, length, scope, shift == 2 ? MetalHostRead.Program : MetalHostRead.Commands) != AbandonCause.None)
            {
                return false;
            }
        }

        _takesKeptFromOwners++;
        assumptions.TakenByReads = true;
        return true;
    }

    // Takes the lowest run of set bits out of blocks, as the range it stands for.
    private static bool NextRun(ref ulong blocks, int shift, ulong address, out ulong start, out ulong length)
    {
        if (blocks == 0)
        {
            start = length = 0;
            return false;
        }

        var first = BitOperations.TrailingZeroCount(blocks);
        var count = BitOperations.TrailingZeroCount(~(blocks >> first));
        blocks &= count + first >= 64 ? 0 : ulong.MaxValue << (first + count);
        start = address + ((ulong)first << shift);
        length = (ulong)count << shift;
        return true;
    }

    // Draws' takes refused for the host's answers, by kind. The worker's.
    private readonly long[] _drawTakeRefusals = new long[5];

    void SharpEmu.Libs.Gpu.Rendering.IConcurrentResolveHost.NoteDrawTakeRefused() => _drawTakeRefusals[(int)_lastTakeRefusal.Kind]++;

    // Dispatches whose take was refused, by program (SHARPEMU_METAL_V2_TAKE_REFUSALS=1): how often, what for, and where last.
    private readonly Dictionary<ulong, (long Count, long[] Kinds, ulong Address, ulong Size)> _takeRefusalsByProgram = new();
    private long _takeRefusalsReported;
    private const int MaxReportedTakeRefusals = 10;

    void SharpEmu.Libs.Gpu.Rendering.IConcurrentResolveHost.NoteTakeRefused(ulong program)
    {
        var (kind, address, size) = _lastTakeRefusal;
        _takeRefusals[(int)kind]++;
        if (LiveSwitches.TakeRefusals.Value == 0)
        {
            return;
        }

        var kinds = _takeRefusalsByProgram.TryGetValue(program, out var known) ? known.Kinds : new long[TakeRefusalNames.Length];
        kinds[(int)kind]++;
        _takeRefusalsByProgram[program] = (known.Count + 1, kinds, address, size);
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (now - _takeRefusalsReported < 2 * System.Diagnostics.Stopwatch.Frequency)
        {
            return;
        }

        _takeRefusalsReported = now;
        var text = new System.Text.StringBuilder("[METAL-V2][TAKE-REFUSED]");
        text.Append(FormattableString.Invariant($" programs={_takeRefusalsByProgram.Count} takes={_takeRefusalsByProgram.Values.Sum(static entry => entry.Count)}"));
        foreach (var (hash, entry) in _takeRefusalsByProgram.OrderByDescending(static pair => pair.Value.Count).Take(MaxReportedTakeRefusals))
        {
            text.Append(FormattableString.Invariant($" 0x{hash:X16}={entry.Count}("));
            text.AppendJoin(',', entry.Kinds.Select(static (count, index) => (count, index)).Where(static pair => pair.count != 0)
                .Select(static pair => $"{TakeRefusalNames[pair.index]}:{pair.count}"));
            text.Append(FormattableString.Invariant($")@0x{entry.Address:X}+0x{entry.Size:X}"));
        }

        Console.Error.WriteLine(text.ToString());
        _takeRefusalsByProgram.Clear();
    }

    // kept: tests of a page or line a write (writes) or an owner (owners) touches beside what was read, each of which refused
    // the take before. refused, draws_refused: dispatches and draws still refused, by what refused them.
    internal string TakeExactReadCounters()
    {
        var text = new System.Text.StringBuilder("take_exact_reads=(kept=[writes:");
        text.Append(Interlocked.Exchange(ref _takesKeptFromWrites, 0)).Append(",owners:").Append(Interlocked.Exchange(ref _takesKeptFromOwners, 0)).Append("],refused=[");
        for (var index = 0; index < _takeRefusals.Length; index++)
        {
            text.Append(index == 0 ? string.Empty : ",").Append(TakeRefusalNames[index]).Append(':').Append(Interlocked.Exchange(ref _takeRefusals[index], 0));
        }

        text.Append("],draws_refused=[");
        for (var index = 0; index < _drawTakeRefusals.Length; index++)
        {
            text.Append(index == 0 ? string.Empty : ",").Append(TakeRefusalNames[index]).Append(':').Append(Interlocked.Exchange(ref _drawTakeRefusals[index], 0));
        }

        return text.Append("])").ToString();
    }
}
