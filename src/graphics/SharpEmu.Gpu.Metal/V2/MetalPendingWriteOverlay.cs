// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The bytes of command-processor writes the GPU has been told to make but has not made
/// yet, by guest address, so that what runs at parse time reads them as written.
/// </summary>
/// <remarks>
/// The hardware's command processor sees its own writes at once; on this host they land
/// when the GPU reaches them, in order with the labels around them. Until then a read
/// that overlaps one takes its bytes from here instead of waiting for the GPU or reading
/// what memory held before. An entry stops answering for bytes any later write covers -
/// a shader store, a fill, a copy, a label, a host write - because from then on program
/// order says those bytes are someone else's; and it is dropped once its submission has
/// completed, when memory itself holds it (and the guest may since have written over it).
/// </remarks>
internal sealed class MetalPendingWriteOverlay
{
    private const int PageShift = 12;

    // An entry is published under the lock; reads may come from a prefetch thread.
    private readonly object _gate = new();
    private readonly Dictionary<ulong, List<Entry>> _pages = new();
    private const int MaxSpareLists = 256;
    private readonly Stack<List<Entry>> _spareLists = new();
    // Entries that retire by serial, oldest first. A held entry (AddHeld) is not in it: its serial never completes, so
    // at the head it would stop every retire behind it until its landing (the 256-entry retire cap included).
    private readonly Queue<Entry> _order = new();
    private ulong _sequence;
    private int _count;
    private int _heldCount;
    private long _version;

    // Every read the command stream and the resource walks make asks this overlay first (each
    // packet header, every word a cached materialization validates), and almost none of them
    // lands on a page a pending write is on. A count per hashed page of the entries listed on it
    // answers that without the lock: a range none of whose pages counts anything overlaps no
    // entry. The counts change under the lock with the page lists; a read that races an add
    // sees the overlay either before or after it, as it would by taking the lock first or second.
    // A collision only sends the read on to the locked walk.
    private const int FilterBits = 14;
    private const ulong FilterMaxPages = 64;
    private readonly int[]? _pageFilter;

    // The same count per 2 MiB region, for the ranges too long to ask page by page: a written buffer of a few megabytes, of
    // which a frame binds thousands, took the lock and walked every page any entry is on, twice (two overlays).
    private const int RegionShift = 9;
    private const int RegionFilterBits = 12;
    private const ulong FilterMaxRegions = 256;
    private readonly int[]? _regionFilter;

    /// <param name="pageFilter">False takes the lock for every read, as before the page filter.</param>
    public MetalPendingWriteOverlay(bool pageFilter = true)
    {
        _pageFilter = pageFilter ? new int[1 << FilterBits] : null;
        _regionFilter = pageFilter ? new int[1 << RegionFilterBits] : null;
    }

    private sealed class Entry
    {
        public ulong Address;
        public byte[] Bytes = [];
        public ulong Serial;
        public ulong Sequence;
        public byte[]? Baseline;
        // The bytes a later write covers: a bit per byte for an entry of up to 64 bytes (a dword, a qword, a
        // label: all of them in practice), so a partial forget allocates nothing; a flag array for a longer one.
        public ulong DeadMask;
        public bool[]? Dead;
        public bool Removed;

        public ulong End => Address + (ulong)Bytes.Length;

        public bool IsDead(ulong offset) =>
            Dead is null ? offset < 64 && ((DeadMask >> (int)offset) & 1) != 0 : Dead[offset];

        public void MarkDead(int start, int count)
        {
            if (Bytes.Length <= 64)
            {
                DeadMask |= (count == 64 ? ulong.MaxValue : (1UL << count) - 1) << start;
                return;
            }

            (Dead ??= new bool[Bytes.Length]).AsSpan(start, count).Fill(true);
        }
    }

    // SHARPEMU_METAL_V2_OVERLAY_FORGET_VERSION=0 moves the version on every forget again, as before.
    private static readonly bool ForgetBumpsOnlyOnChange =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_OVERLAY_FORGET_VERSION");

    // A command-processor write is almost always a dword or a qword, and one entry with its
    // byte array per write was garbage the worker made at every draw's occlusion dump. Entries
    // of up to MaxPooledBytes are kept, by size, once they have left the page lists and the
    // order queue, and reused by the next write of that size. Guarded by the gate.
    private const int MaxPooledBytes = 16;
    // A frame can retire thousands of occlusion-dump writes together. A 256-entry pool
    // discarded most of that burst, allocating entries and byte arrays again next frame.
    // Bound the total across sizes, rather than multiplying the limit by every size bin.
    internal const int MaxPooledEntries = 8192;
    private readonly Stack<Entry>[] _spareEntries = [new(), new(), new(), new(), new()];
    private int _spareEntryCount;

    internal int SpareEntryCount
    {
        get { lock (_gate) return _spareEntryCount; }
    }

    private Entry RentEntry(int length)
    {
        if (length <= MaxPooledBytes && (length & 3) == 0 && _spareEntries[length >> 2] is { Count: > 0 } spare)
        {
            _spareEntryCount--;
            return spare.Pop();
        }

        return new Entry { Bytes = new byte[length] };
    }

    // Only an entry dequeued from the order queue and removed: nothing lists it any more.
    private void RecycleEntry(Entry entry)
    {
        var length = entry.Bytes.Length;
        // A held entry is never reused: its handle may still be released after a forget or a clear dropped it.
        if (length == 0 || length > MaxPooledBytes || (length & 3) != 0 || entry.Serial == HeldSerial ||
            _spareEntryCount >= MaxPooledEntries)
        {
            return;
        }

        entry.Baseline = null;
        entry.Dead = null;
        entry.DeadMask = 0;
        entry.Removed = false;
        _spareEntries[length >> 2].Push(entry);
        _spareEntryCount++;
    }

    /// <summary>Entries not yet dropped. Zero is the fast path every read checks first.</summary>
    public int Count => Volatile.Read(ref _count);

    /// <summary>
    /// Changes on every add, forget and clear (a forget stands for a newer write over the
    /// range); retiring landed entries leaves it alone.
    /// </summary>
    public long Version => Volatile.Read(ref _version);

    /// <summary>Reads guest memory as it stands, without waiting for anything.</summary>
    public delegate bool RawBytesReader(ulong address, Span<byte> destination);

    /// <summary>
    /// Records the bytes a write recorded into <paramref name="serial"/> will land.
    /// <paramref name="baseline"/>, when given, is what memory held over them at that point:
    /// <see cref="DropChangedBaselines"/> uses it to tell that someone else has written there since.
    /// </summary>
    public void Add(ulong address, ReadOnlySpan<byte> bytes, ulong serial, ReadOnlySpan<byte> baseline = default)
    {
        if (bytes.IsEmpty)
        {
            return;
        }

        lock (_gate)
        {
            AddLocked(address, bytes, serial, baseline);
        }
    }

    /// <summary>
    /// <see cref="Add"/> for <paramref name="count"/> eight-byte entries holding one value,
    /// <paramref name="strideBytes"/> apart, under one hold of the gate. Each is its own entry, so a
    /// later write over one of them forgets that one only, exactly as if added one by one.
    /// </summary>
    public void AddQwords(ulong address, int count, ulong strideBytes, ulong value, ulong serial)
    {
        if (count <= 0)
        {
            return;
        }

        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        lock (_gate)
        {
            for (var index = 0; index < count; index++)
            {
                AddLocked(address + (ulong)index * strideBytes, bytes, serial, default);
            }
        }
    }

    /// <summary>
    /// Records the bytes of a write the host lands itself when its submission completes (a completion-landed
    /// command-processor store): unlike <see cref="Add"/>, the entry does not retire when the GPU has finished that
    /// submission, which is before the host has run its completion work, but only at <see cref="Release"/>, which the
    /// landing calls once the bytes are in memory. A later write over the bytes forgets them as for any entry. The
    /// returned handle is for <see cref="Release"/> only.
    /// </summary>
    public object AddHeld(ulong address, ReadOnlySpan<byte> bytes)
    {
        if (bytes.IsEmpty)
        {
            throw new ArgumentException("A held overlay entry needs bytes.", nameof(bytes));
        }

        lock (_gate)
        {
            return AddLocked(address, bytes, HeldSerial, default);
        }
    }

    /// <summary>Held entries (<see cref="AddHeld"/>) not released or forgotten yet: bytes memory does not hold yet.</summary>
    internal int HeldCount
    {
        get { lock (_gate) return _heldCount; }
    }

    /// <summary>
    /// Drops an entry <see cref="AddHeld"/> made: its bytes are in memory now. Reads answer the same bytes before and
    /// after, so the version does not move.
    /// </summary>
    public void Release(object handle)
    {
        var entry = (Entry)handle;
        lock (_gate)
        {
            RemoveLocked(entry);
        }
    }

    // A held entry's serial: no completed serial reaches it, so only Release drops it.
    private const ulong HeldSerial = ulong.MaxValue;

    private Entry AddLocked(ulong address, ReadOnlySpan<byte> bytes, ulong serial, ReadOnlySpan<byte> baseline)
    {
        Interlocked.Increment(ref _version);
        var held = serial == HeldSerial;
        // A held entry is not rented: it is never given back (RecycleEntry), so renting one would drain the pool.
        var entry = held ? new Entry { Bytes = new byte[bytes.Length] } : RentEntry(bytes.Length);
        entry.Address = address;
        bytes.CopyTo(entry.Bytes);
        entry.Serial = serial;
        entry.Sequence = ++_sequence;
        if (baseline.Length == bytes.Length)
        {
            entry.Baseline = baseline.ToArray();
        }

        for (var page = address >> PageShift; page <= (entry.End - 1) >> PageShift; page++)
        {
            if (!_pages.TryGetValue(page, out var list))
            {
                _pages[page] = list = _spareLists.Count != 0 ? _spareLists.Pop() : new List<Entry>(2);
            }

            list.Add(entry);
            if (_pageFilter is not null)
            {
                Interlocked.Increment(ref _pageFilter[FilterSlot(page)]);
                Interlocked.Increment(ref _regionFilter![RegionSlot(page >> RegionShift)]);
            }
        }

        if (held)
        {
            _heldCount++;
        }
        else
        {
            _order.Enqueue(entry);
        }

        _count++;
        return entry;
    }

    /// <summary>Drops every entry whose submission has completed.</summary>
    public void Retire(ulong completedSerial)
    {
        lock (_gate)
        {
            while (_order.Count != 0 && (_order.Peek().Serial <= completedSerial || _order.Peek().Removed))
            {
                var entry = _order.Dequeue();
                RemoveLocked(entry);
                RecycleEntry(entry);
            }
        }
    }

    /// <summary>A later write covers this range: no pending entry speaks for it any more.</summary>
    public void Forget(ulong address, ulong size)
    {
        Interlocked.Increment(ref _version);
        ForgetCore(address, size);
    }

    /// <summary>
    /// <see cref="Forget"/> for a store the GPU write ranges are told of right after (so their own version
    /// moves for it): this overlay's version moves only when an entry stopped speaking for some of the
    /// range. A forget that finds nothing there leaves what a read through the overlay answers as it was,
    /// and a cache keyed on the version need not drop what it holds on every dump.
    /// </summary>
    public void ForgetRecordedWrite(ulong address, ulong size)
    {
        if (!ForgetBumpsOnlyOnChange)
        {
            Interlocked.Increment(ref _version);
        }

        ForgetCore(address, size);
    }

    private void ForgetCore(ulong address, ulong size)
    {
        if (size == 0 || Count == 0 || !MayOverlap(address, size))
        {
            return;
        }

        lock (_gate)
        {
            var forget = new ForgetVisitor(this, address, size);
            ForEachOverlapping(address, size, ref forget);
        }
    }

    /// <summary>
    /// Drops the entries over the range whose baseline memory no longer holds: the guest CPU
    /// wrote there after the entry was recorded, and the entry no longer speaks for it. A
    /// read that fails also drops the entry, since nothing is known about those bytes.
    /// </summary>
    public void DropChangedBaselines(ulong address, ulong size, RawBytesReader read)
    {
        if (size == 0 || Count == 0 || !MayOverlap(address, size))
        {
            return;
        }

        lock (_gate)
        {
            var visit = new BaselineVisitor(this, read);
            ForEachOverlapping(address, size, ref visit);
        }
    }

    /// <summary>
    /// Drops every entry the GPU lands (<see cref="Add"/>): some write of unknown extent was recorded, and memory, once
    /// the reader has waited for it, holds those bytes or the newer ones. A held entry (<see cref="AddHeld"/>) stays: its
    /// bytes reach memory only at its landing, so a reader that went to memory instead would read the bytes from before
    /// the store. An unbounded GPU writer lands every owed store before it is recorded
    /// (MetalRenderHost.NoteUnboundedGuestMemoryWrite), so none is held then; one that stays is a bounded writer's
    /// (SHARPEMU_METAL_V2_CONSERVATIVE_READS), which is ordered after the stores over its own bytes and leaves the others'
    /// bytes the newest.
    /// </summary>
    public void Clear()
    {
        Interlocked.Increment(ref _version);
        lock (_gate)
        {
            while (_order.Count != 0)
            {
                var entry = _order.Dequeue();
                RemoveLocked(entry);
                RecycleEntry(entry);
            }
        }
    }

    /// <summary>
    /// How much of a range pending writes cover, after dropping those whose submission has
    /// completed. <paramref name="completedSerial"/> is asked for only when the range
    /// overlaps an entry at all, since asking the GPU is a message send.
    /// </summary>
    public MetalOverlayCoverage Coverage(ulong address, ulong size, Func<ulong> completedSerial)
    {
        if (size == 0 || Count == 0 || !MayOverlap(address, size))
        {
            return MetalOverlayCoverage.None;
        }

        lock (_gate)
        {
            if (!AnyOverlapLocked(address, size))
            {
                return MetalOverlayCoverage.None;
            }

            RetireOverlappingLocked(address, size, completedSerial());
            if (size > 64 * 1024)
            {
                return AnyOverlapLocked(address, size) ? MetalOverlayCoverage.Partial : MetalOverlayCoverage.None;
            }

            // Rented rather than allocated: this answers every word-line the command
            // processor parses while any write is pending.
            var covered = System.Buffers.ArrayPool<bool>.Shared.Rent((int)size);
            try
            {
                Array.Clear(covered, 0, (int)size);
                var coverage = new CoverageVisitor(address, size, covered);
                ForEachOverlapping(address, size, ref coverage);
                if (!coverage.Any)
                {
                    return MetalOverlayCoverage.None;
                }

                return Array.IndexOf(covered, false, 0, (int)size) < 0
                    ? MetalOverlayCoverage.Full
                    : MetalOverlayCoverage.Partial;
            }
            finally
            {
                System.Buffers.ArrayPool<bool>.Shared.Return(covered);
            }
        }
    }
    /// <summary>
    /// <see cref="Coverage"/> and <see cref="Apply"/> at one moment, for a range of up to 64 bytes: true when the
    /// pending writes cover every byte of it, with <paramref name="destination"/> holding their bytes, oldest first.
    /// A forget or a retire from another thread cannot fall between the test and the read. False leaves
    /// <paramref name="destination"/> partly written, for the caller to discard.
    /// </summary>
    public bool TryReadCovered(ulong address, Span<byte> destination, Func<ulong> completedSerial)
    {
        var size = (ulong)destination.Length;
        if (size == 0 || size > 64 || Count == 0 || !MayOverlap(address, size))
        {
            return false;
        }

        lock (_gate)
        {
            if (!AnyOverlapLocked(address, size))
            {
                return false;
            }

            RetireOverlappingLocked(address, size, completedSerial());
            var collect = new CollectVisitor();
            ForEachOverlapping(address, size, ref collect);
            if (collect.Entries is not { } entries)
            {
                return false;
            }

            entries.Sort(static (left, right) => left.Sequence.CompareTo(right.Sequence));
            ulong covered = 0;
            foreach (var entry in entries)
            {
                var start = Math.Max(address, entry.Address);
                var end = Math.Min(address + size, entry.End);
                for (var at = start; at < end; at++)
                {
                    if (!entry.IsDead(at - entry.Address))
                    {
                        destination[(int)(at - address)] = entry.Bytes[at - entry.Address];
                        covered |= 1UL << (int)(at - address);
                    }
                }
            }

            return covered == (size == 64 ? ulong.MaxValue : (1UL << (int)size) - 1);
        }
    }

    /// <summary>
    /// <see cref="TryReadCovered"/> for each aligned dword of a range of up to 256 bytes, at one moment: bit i of the
    /// result is set when the pending writes cover all four bytes of dword i, whose bytes <paramref name="destination"/>
    /// then holds. The bytes of a dword whose bit is clear are left partly written, for the caller to discard.
    /// </summary>
    public ulong ReadCoveredWords(ulong address, Span<byte> destination, Func<ulong> completedSerial)
    {
        var size = (ulong)destination.Length;
        if (size == 0 || size > 256 || ((address | size) & 3) != 0 || Count == 0 || !MayOverlap(address, size))
        {
            return 0;
        }

        Span<ulong> covered = stackalloc ulong[4];
        lock (_gate)
        {
            if (!AnyOverlapLocked(address, size))
            {
                return 0;
            }

            RetireOverlappingLocked(address, size, completedSerial());
            var collect = new CollectVisitor();
            ForEachOverlapping(address, size, ref collect);
            if (collect.Entries is not { } entries)
            {
                return 0;
            }

            entries.Sort(static (left, right) => left.Sequence.CompareTo(right.Sequence));
            foreach (var entry in entries)
            {
                var start = Math.Max(address, entry.Address);
                var end = Math.Min(address + size, entry.End);
                for (var at = start; at < end; at++)
                {
                    if (!entry.IsDead(at - entry.Address))
                    {
                        var offset = (int)(at - address);
                        destination[offset] = entry.Bytes[at - entry.Address];
                        covered[offset >> 6] |= 1UL << (offset & 63);
                    }
                }
            }
        }

        ulong words = 0;
        for (var word = 0; word < (int)(size >> 2); word++)
        {
            var offset = word * sizeof(uint);
            if (((covered[offset >> 6] >> (offset & 63)) & 0xF) == 0xF)
            {
                words |= 1UL << word;
            }
        }

        return words;
    }

    /// <summary>Writes the pending bytes over <paramref name="destination"/>, oldest first.</summary>
    public void Apply(ulong address, Span<byte> destination)
    {
        if (destination.IsEmpty || Count == 0 || !MayOverlap(address, (ulong)destination.Length))
        {
            return;
        }

        lock (_gate)
        {
            var size = (ulong)destination.Length;
            List<Entry>? entries = null;
            var collect = new CollectVisitor();
            ForEachOverlapping(address, size, ref collect);
            entries = collect.Entries;
            if (entries is null)
            {
                return;
            }

            entries.Sort(static (left, right) => left.Sequence.CompareTo(right.Sequence));
            foreach (var entry in entries)
            {
                var start = Math.Max(address, entry.Address);
                var end = Math.Min(address + size, entry.End);
                for (var at = start; at < end; at++)
                {
                    if (!entry.IsDead(at - entry.Address))
                    {
                        destination[(int)(at - address)] = entry.Bytes[at - entry.Address];
                    }
                }
            }
        }
    }

    // False only when no entry overlaps the range; true may be a collision, or an entry in the same region of a long range.
    // A negative answer proves no overlay bytes are in this range without retiring
    // entries or reading their baselines. A positive answer still needs the locked path.
    public bool MayOverlap(ulong address, ulong size)
    {
        if (_pageFilter is null)
        {
            return true;
        }

        var firstPage = address >> PageShift;
        var lastPage = (address + size - 1) >> PageShift;
        if (lastPage - firstPage >= FilterMaxPages)
        {
            return MayOverlapRegions(firstPage >> RegionShift, lastPage >> RegionShift);
        }

        for (var page = firstPage; page <= lastPage; page++)
        {
            if (Volatile.Read(ref _pageFilter[FilterSlot(page)]) != 0)
            {
                return true;
            }
        }

        return false;
    }

    private bool MayOverlapRegions(ulong first, ulong last)
    {
        if (last - first >= FilterMaxRegions)
        {
            return true;
        }

        for (var region = first; region <= last; region++)
        {
            if (Volatile.Read(ref _regionFilter![RegionSlot(region)]) != 0)
            {
                return true;
            }
        }

        return false;
    }

    private static int RegionSlot(ulong region) => (int)((region * 0x9E3779B97F4A7C15UL) >> (64 - RegionFilterBits));

    private static int FilterSlot(ulong page) => (int)((page * 0x9E3779B97F4A7C15UL) >> (64 - FilterBits));

    private bool AnyOverlapLocked(ulong address, ulong size)
    {
        var any = new AnyVisitor();
        ForEachOverlapping(address, size, ref any);
        return any.Found;
    }

    private void RetireOverlappingLocked(ulong address, ulong size, ulong completedSerial)
    {
        var retire = new RetireVisitor(completedSerial);
        ForEachOverlapping(address, size, ref retire);
        var landed = retire.Landed;

        if (landed is not null)
        {
            foreach (var entry in landed)
            {
                RemoveLocked(entry);
            }
        }
    }

    // Visits each live entry overlapping the range once, in no particular order.
    private void ForEachOverlapping<TVisitor>(ulong address, ulong size, ref TVisitor visit)
        where TVisitor : struct, IEntryVisitor
    {
        if (_pages.Count == 0)
        {
            return;
        }

        var end = address + size;
        var firstPage = address >> PageShift;
        var lastPage = (end - 1) >> PageShift;
        Entry? previous = null;
        HashSet<Entry>? seen = null;
        if (lastPage - firstPage >= (ulong)_pages.Count)
        {
            // A range longer than the pages entries are on: only those pages are walked. The
            // order queue was walked here before, and it holds every entry until its submission
            // retires, forgotten ones too: GTA V's thousands of occlusion-dump qwords made each
            // fill, copy and written binding over 256 KiB scan them all (15% of its GPU worker).
            // A visit may drop a page's list, so the pages are taken first.
            _longRangePages.Clear();
            foreach (var page in _pages.Keys)
            {
                if (page >= firstPage && page <= lastPage)
                {
                    _longRangePages.Add(page);
                }
            }

            foreach (var page in _longRangePages)
            {
                if (_pages.TryGetValue(page, out var list))
                {
                    VisitPage(list, address, end, ref previous, ref seen, ref visit);
                }
            }

            return;
        }

        for (var page = firstPage; page <= lastPage; page++)
        {
            // The counts change with the lists, under the gate this walk holds.
            if ((_pageFilter is null || _pageFilter[FilterSlot(page)] != 0) && _pages.TryGetValue(page, out var list))
            {
                VisitPage(list, address, end, ref previous, ref seen, ref visit);
            }
        }
    }

    // The long-range walk's pages; under the gate.
    private readonly List<ulong> _longRangePages = new();

    private static void VisitPage<TVisitor>(
        List<Entry> list, ulong address, ulong end, ref Entry? previous, ref HashSet<Entry>? seen, ref TVisitor visit)
        where TVisitor : struct, IEntryVisitor
    {
        // Backwards, so a visit that removes the entry it was given keeps the walk valid.
        for (var index = list.Count - 1; index >= 0; index--)
        {
            if (index >= list.Count)
            {
                continue;
            }

            var entry = list[index];
            if (entry.Removed || entry.Address >= end || address >= entry.End)
            {
                continue;
            }

            // An entry spanning pages is listed on each; visit it once.
            if (entry.End - 1 >> PageShift != entry.Address >> PageShift)
            {
                if (entry == previous || !(seen ??= new HashSet<Entry>()).Add(entry))
                {
                    continue;
                }
            }

            previous = entry;
            visit.Visit(entry);
        }
    }

    // Struct visitors, so a probe allocates neither a closure nor a delegate.
    private interface IEntryVisitor
    {
        void Visit(Entry entry);
    }

    private struct AnyVisitor : IEntryVisitor
    {
        public bool Found;

        public void Visit(Entry entry) => Found = true;
    }

    private struct CollectVisitor : IEntryVisitor
    {
        public List<Entry>? Entries;

        public void Visit(Entry entry) => (Entries ??= new List<Entry>(2)).Add(entry);
    }

    private struct RetireVisitor(ulong completedSerial) : IEntryVisitor
    {
        public List<Entry>? Landed;

        public void Visit(Entry entry)
        {
            if (entry.Serial <= completedSerial)
            {
                (Landed ??= new List<Entry>(2)).Add(entry);
            }
        }
    }

    private struct CoverageVisitor(ulong address, ulong size, bool[] covered) : IEntryVisitor
    {
        public bool Any;

        public void Visit(Entry entry)
        {
            var start = Math.Max(address, entry.Address);
            var end = Math.Min(address + size, entry.End);
            for (var at = start; at < end; at++)
            {
                if (!entry.IsDead(at - entry.Address))
                {
                    covered[at - address] = true;
                    Any = true;
                }
            }
        }
    }

    private struct BaselineVisitor(MetalPendingWriteOverlay owner, RawBytesReader read) : IEntryVisitor
    {
        public void Visit(Entry entry)
        {
            if (entry.Baseline is null)
            {
                return;
            }

            Span<byte> now = stackalloc byte[entry.Baseline.Length];
            if (!read(entry.Address, now) || !now.SequenceEqual(entry.Baseline))
            {
                owner.RemoveLocked(entry);
            }
        }
    }

    private struct ForgetVisitor(MetalPendingWriteOverlay owner, ulong address, ulong size) : IEntryVisitor
    {
        public void Visit(Entry entry)
        {
            var start = Math.Max(address, entry.Address);
            var end = Math.Min(address + size, entry.End);
            // After the change, under the gate: a version a reader sees moved came with the entry's new state.
            if (start <= entry.Address && end >= entry.End)
            {
                owner.RemoveLocked(entry);
            }
            else
            {
                entry.MarkDead((int)(start - entry.Address), (int)(end - start));
            }

            Interlocked.Increment(ref owner._version);
        }
    }

    private void RemoveLocked(Entry entry)
    {
        if (entry.Removed)
        {
            return;
        }

        entry.Removed = true;
        _count--;
        if (entry.Serial == HeldSerial)
        {
            _heldCount--;
        }

        for (var page = entry.Address >> PageShift; page <= (entry.End - 1) >> PageShift; page++)
        {
            if (_pages.TryGetValue(page, out var list))
            {
                // A forget walks a page's list from its end, so the entry it drops is usually
                // the last one; a retire drops the oldest, which List.Remove finds first.
                if (list.Count != 0 && list[^1] == entry)
                {
                    list.RemoveAt(list.Count - 1);
                }
                else
                {
                    list.Remove(entry);
                }

                if (list.Count == 0)
                {
                    _pages.Remove(page);
                    // Reused by the next write's page: one list per page per write was garbage.
                    if (_spareLists.Count < MaxSpareLists)
                    {
                        _spareLists.Push(list);
                    }
                }
            }

            if (_pageFilter is not null)
            {
                Interlocked.Decrement(ref _pageFilter[FilterSlot(page)]);
                Interlocked.Decrement(ref _regionFilter![RegionSlot(page >> RegionShift)]);
            }
        }
    }
}

internal enum MetalOverlayCoverage
{
    None,
    Partial,
    Full,
}
