// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Acm;

/// <summary>
/// Guest spectra the convolution reverb reads on every call (an input channel's history ring, a filter channel's
/// partitions), kept widened to singles between calls together with facts about each partition. An entry is only used
/// after the guest bytes compare equal to the bytes it was built from, so it is exact: the widened values and the
/// facts are a pure function of those bytes. A filter is static and a history ring changes by one partition per call,
/// which this job writes itself, so in steady state every call is a hit and no half is widened twice.
/// SHARPEMU_ACM_REVERB_CACHE=0 turns it off (the job then reads and widens everything on each call).
/// </summary>
/// <remarks>
/// Threading (a title runs jobs from many guest threads at once):
/// <list type="bullet">
/// <item>The table, the byte count, the use clock, the eviction counters and every entry's <see cref="Entry.Evicted"/>
/// and <see cref="Entry.LastUse"/> belong to <c>_tableLock</c>. The table is only ever enumerated under it.</item>
/// <item>An entry's contents (buffers, layout, facts, <see cref="Entry.Valid"/>) belong to the thread that holds its
/// <see cref="Entry.Gate"/>, from <see cref="TryAcquire"/> to <see cref="Release"/>; a job holds its entries until it
/// writes its last output. A busy entry is never waited for: the job works on a private copy instead.</item>
/// <item>Lock order: a thread may take <c>_tableLock</c> while it holds gates; under <c>_tableLock</c> a gate is only
/// tried (<see cref="Monitor.TryEnter(object)"/>), never waited for, so the two cannot deadlock.</item>
/// <item>Eviction takes the victim's gate, so it never removes an entry a job is using; a thread that found an entry
/// just before it was evicted sees <see cref="Entry.Evicted"/> once it holds the gate and looks it up again.</item>
/// <item>The byte count is the sum of the footprints of the entries in the table: a holder's growth is added under
/// <c>_tableLock</c> unless the entry was evicted, and an eviction subtracts the footprint it read under the gate.</item>
/// </list>
/// </remarks>
internal sealed class AcmSpectrumCache
{
    // Raw plus widened bytes of every entry together. The reverb of one game holds a few rings and filters of 1-2 MB
    // each; past this the least recently used idle entries go, and a range larger than this is never cached.
    internal const long DefaultBudgetBytes = 96L * 1024 * 1024;

    private readonly object _tableLock = new();
    private readonly Dictionary<Key, Entry> _entries = [];
    private readonly long _budgetBytes;
    private long _bytes;
    private long _peakBytes;
    private long _clock;
    private long _evictions;
    private long _oversize;
    private long _zeroPartitionsSkipped;
    private int _oversizeLogged;

    internal AcmSpectrumCache(long budgetBytes = DefaultBudgetBytes) => _budgetBytes = budgetBytes;

    internal static AcmSpectrumCache Shared { get; } = new();

    internal long Bytes
    {
        get
        {
            lock (_tableLock)
            {
                return _bytes;
            }
        }
    }

    /// <summary>The most bytes the table held at once, since this cache was made.</summary>
    internal long PeakBytes
    {
        get
        {
            lock (_tableLock)
            {
                return _peakBytes;
            }
        }
    }

    internal int Count
    {
        get
        {
            lock (_tableLock)
            {
                return _entries.Count;
            }
        }
    }

    /// <summary>Entries the budget evicted, since this cache was made.</summary>
    internal long Evictions => Interlocked.Read(ref _evictions);

    /// <summary>Lookups refused because the range alone is larger than the budget, since this cache was made.</summary>
    internal long Oversize => Interlocked.Read(ref _oversize);

    /// <summary>History partitions of zeros whose mix the jobs skipped, since this cache was made.</summary>
    internal long ZeroPartitionsSkipped => Interlocked.Read(ref _zeroPartitionsSkipped);

    internal void CountZeroPartitionSkipped()
    {
        Interlocked.Increment(ref _zeroPartitionsSkipped);
        AcmReverbStats.SkippedZero(1);
    }

    internal enum Kind : byte
    {
        History,
        Filter,
    }

    internal readonly record struct Key(Kind Kind, ulong Address, int Length, uint Format);

    /// <summary>
    /// The entry for a range, locked for the caller, or null when another job holds it or the range is larger than
    /// the budget (the caller then works without the cache for this range). The caller must <see cref="Release"/> it.
    /// </summary>
    internal Entry? TryAcquire(Kind kind, ulong address, int length, uint format)
    {
        var key = new Key(kind, address, length, format);
        if (Entry.FootprintOf(key) > _budgetBytes)
        {
            Interlocked.Increment(ref _oversize);
            AcmReverbStats.Oversize();
            if (Interlocked.Exchange(ref _oversizeLogged, 1) == 0)
            {
                Console.Error.WriteLine(
                    $"[LOADER][WARN] acm.reverb_cache refused a {kind} range of {length} bytes at 0x{address:X}: " +
                    $"{Entry.FootprintOf(key)} bytes cached is over the budget of {_budgetBytes}; it is read on every call");
            }

            return null;
        }

        // Twice at most: the first entry found may be evicted between the lookup and taking its gate.
        for (var attempt = 0; attempt < 2; attempt++)
        {
            Entry entry;
            lock (_tableLock)
            {
                if (!_entries.TryGetValue(key, out entry!))
                {
                    entry = new Entry(key);
                    _entries.Add(key, entry);
                }

                entry.LastUse = ++_clock;
            }

            if (!Monitor.TryEnter(entry.Gate))
            {
                AcmReverbStats.Contended();
                return null;
            }

            bool evicted;
            lock (_tableLock)
            {
                evicted = entry.Evicted;
            }

            if (!evicted)
            {
                return entry;
            }

            Monitor.Exit(entry.Gate);
        }

        AcmReverbStats.Contended();
        return null;
    }

    /// <summary>Unlocks an entry; trims the table if it is over the budget (entries in use may have kept it so).</summary>
    internal void Release(Entry entry)
    {
        Monitor.Exit(entry.Gate);
        if (Volatile.Read(ref _bytes) <= _budgetBytes)
        {
            return;
        }

        lock (_tableLock)
        {
            if (_bytes > _budgetBytes)
            {
                Trim(keep: null);
            }
        }
    }

    /// <summary>
    /// Makes the entry hold the guest bytes at its address: a compare when it is valid, else a read and a rebuild.
    /// False when the range cannot be read. The caller holds the entry. With <paramref name="spread"/> above 1 the
    /// compare is spread over that many calls (<see cref="StillHolds"/>).
    /// </summary>
    internal bool Refresh(ICpuMemory memory, Entry entry, ReadOnlySpan<int> partitionBytes, out bool hit, int spread = 1)
    {
        hit = false;
        if (entry.Valid && partitionBytes.SequenceEqual(entry.PartitionBytes))
        {
            var turn = NextTurn(entry, ref spread);
            if (StillHolds(memory, entry, 0, entry.Raw.Length, turn, spread))
            {
                hit = true;
                return true;
            }
        }

        Account(entry, entry.Allocate(partitionBytes));
        if (!memory.TryRead(entry.Key.Address, entry.Raw))
        {
            entry.Valid = false;
            return false;
        }

        entry.Rebuild();
        return true;
    }

    /// <summary>
    /// Makes partitions [first, first + count) of a history ring (wrapping at its end) hold the guest bytes: a compare
    /// of each contiguous run, and a read and widening of a run that differs. Only the partitions the job mixes are
    /// checked; the others may be stale, which is harmless because they are checked before any later job mixes them.
    /// False when the range cannot be read. The caller holds the entry.
    /// </summary>
    internal bool RefreshRing(
        ICpuMemory memory, Entry entry, ReadOnlySpan<int> layout, int first, int count, out bool hit, int spread = 1)
    {
        hit = true;
        var turn = NextTurn(entry, ref spread);
        Account(entry, entry.Allocate(layout, keepValues: true));
        var partitions = layout.Length;
        var partitionBytes = layout[0];
        while (count > 0)
        {
            var run = Math.Min(count, partitions - first);
            var offset = first * partitionBytes;
            var raw = entry.Raw.AsSpan(offset, run * partitionBytes);
            var address = entry.Key.Address + (ulong)offset;
            // A partition nobody has compared, read or written since the entry was laid out may hold anything.
            var known = entry.Known.AsSpan(first, run);
            if (StillHolds(memory, entry, offset, raw.Length, turn, known.Contains(false) ? 1 : spread))
            {
                known.Fill(true);
            }
            else
            {
                hit = false;
                if (!memory.TryRead(address, raw))
                {
                    // The bytes no longer match what was widened; start over on the next job.
                    entry.Invalidate();
                    return false;
                }

                for (var partition = first; partition < first + run; partition++)
                {
                    entry.UpdatePartition(partition, partition * partitionBytes);
                }
            }

            count -= run;
            first = (first + run) % partitions;
        }

        return true;
    }

    // The run a spread check compares in full on this call, and whether it may be spread at all.
    private static int NextTurn(Entry entry, ref int spread)
    {
        if (entry.Suspect)
        {
            // A ring's job compares only the partitions it mixes: the others stay unknown until a job uses them.
            entry.Suspect = false;
            Array.Clear(entry.Known);
            spread = 1;
        }

        return entry.Turn++ & int.MaxValue;
    }

    /// <summary>Places a spread check looks at on every call, besides the run whose turn it is.</summary>
    private const int SpreadSamples = 8;

    /// <summary>The bytes compared at each of those places.</summary>
    private const int SpreadSampleBytes = 64;

    /// <summary>
    /// Whether the guest still holds the bytes [offset, offset + length) of an entry. With a spread of 1 all of them are
    /// compared. With a larger one a call compares one of that many equal parts of the entry, the next one on each call,
    /// and a line at a few places across the range: a range that was filled anew differs there at once, and any other
    /// change is found when its part comes round, at most spread calls later. Until then the job uses the old values,
    /// so this is exact only while the title leaves filters and rings in use alone (the job's own writes and
    /// sceAcm_FFT's are known).
    /// </summary>
    internal static bool StillHolds(ICpuMemory memory, Entry entry, int offset, int length, int turn, int spread)
    {
        if (spread <= 1 || length < spread * SpreadSamples * SpreadSampleBytes)
        {
            return Holds(memory, entry, offset, length);
        }

        var part = turn % spread;
        var from = (int)((long)entry.Raw.Length * part / spread) & ~(SpreadSampleBytes - 1);
        var to = part == spread - 1
            ? entry.Raw.Length
            : (int)((long)entry.Raw.Length * (part + 1) / spread) & ~(SpreadSampleBytes - 1);
        from = Math.Max(from, offset);
        to = Math.Min(to, offset + length);
        if (from < to && !Holds(memory, entry, from, to - from))
        {
            return false;
        }

        for (var sample = 0; sample < SpreadSamples; sample++)
        {
            var at = offset + (int)((long)(length - SpreadSampleBytes) * sample / (SpreadSamples - 1));
            if (!Holds(memory, entry, at, SpreadSampleBytes))
            {
                return false;
            }
        }

        return true;
    }

    private static bool Holds(ICpuMemory memory, Entry entry, int offset, int length)
    {
        AcmReverbStats.Compared(length);
        return memory.TryCompare(entry.Key.Address + (ulong)offset, entry.Raw.AsSpan(offset, length), out var equal) && equal;
    }

    /// <summary>Says that an emulated job wrote guest bytes: entries built from them are compared in full next.</summary>
    internal void Rewritten(ulong address, int length)
    {
        lock (_tableLock)
        {
            foreach (var entry in _entries.Values)
            {
                if (AcmExports.Overlaps(address, (ulong)length, entry.Key.Address, (ulong)entry.Key.Length))
                {
                    entry.Suspect = true;
                }
            }
        }
    }

    /// <summary>
    /// The footprints of the entries in the table summed; it must equal <see cref="Bytes"/>. For tests, when no job
    /// runs (a holder may be resizing an entry otherwise).
    /// </summary>
    internal long FootprintOfEntries()
    {
        lock (_tableLock)
        {
            var sum = 0L;
            foreach (var entry in _entries.Values)
            {
                sum += entry.Footprint;
            }

            return sum;
        }
    }

    // A holder's entry changed size by grow bytes: count it while the entry is in the table, then keep the budget.
    private void Account(Entry entry, long grow)
    {
        if (grow == 0)
        {
            return;
        }

        lock (_tableLock)
        {
            if (entry.Evicted)
            {
                return;
            }

            _bytes += grow;
            _peakBytes = Math.Max(_peakBytes, _bytes);
            if (_bytes > _budgetBytes)
            {
                Trim(entry);
            }
        }
    }

    // Under _tableLock: evicts idle entries, least recently used first, until the table fits the budget. Entries held
    // by a job (keep and any this thread holds included) stay, so the table can exceed the budget while they are in
    // use; the release of the last one trims again.
    private void Trim(Entry? keep)
    {
        // Least recently used first. Entries held by a job (this one's included) stay.
        var candidates = new List<Entry>(_entries.Count);
        foreach (var candidate in _entries.Values)
        {
            if (!ReferenceEquals(candidate, keep))
            {
                candidates.Add(candidate);
            }
        }

        candidates.Sort(static (left, right) => left.LastUse.CompareTo(right.LastUse));
        foreach (var victim in candidates)
        {
            if (_bytes <= _budgetBytes)
            {
                break;
            }

            if (Monitor.IsEntered(victim.Gate) || !Monitor.TryEnter(victim.Gate))
            {
                continue;
            }

            try
            {
                _entries.Remove(victim.Key);
                victim.Evicted = true;
                _bytes -= victim.Footprint;
                _evictions++;
                AcmReverbStats.Evicted();
            }
            finally
            {
                Monitor.Exit(victim.Gate);
            }
        }
    }

    /// <summary>Forgets every entry. Entries still held stay with their holders and are no longer counted.</summary>
    internal void Clear()
    {
        lock (_tableLock)
        {
            foreach (var entry in _entries.Values)
            {
                entry.Evicted = true;
            }

            _entries.Clear();
            _bytes = 0;
        }
    }

    internal sealed class Entry
    {
        internal Entry(Key key) => Key = key;

        internal Key Key { get; }

        internal object Gate { get; } = new();

        // Under the cache's table lock.
        internal long LastUse;

        // Under the cache's table lock; set once, when the entry leaves the table.
        internal bool Evicted;

        // Set by any thread: the guest's bytes were written since; the next check compares all of them.
        internal volatile bool Suspect;

        // The rest belongs to the holder of Gate.
        internal bool Valid;

        /// <summary>Checks of the entry so far: whose turn it is in a spread check.</summary>
        internal int Turn;

        /// <summary>Whether each partition has matched the guest's bytes since the entry was laid out (rings).</summary>
        internal bool[] Known = [];

        /// <summary>The guest bytes the entry was built from.</summary>
        internal byte[] Raw = [];

        /// <summary>
        /// Every value of <see cref="Raw"/> as a single (exact), split per partition: the partition's real parts, then
        /// its imaginary parts, at the partition's value offset.
        /// </summary>
        internal float[] Wide = [];

        /// <summary>Where each partition starts in <see cref="Wide"/> (two values per bin).</summary>
        internal int[] ValueOffsets = [];

        /// <summary>Bytes of each partition in <see cref="Raw"/>, in order.</summary>
        internal int[] PartitionBytes = [];

        /// <summary>Whether each partition holds only finite values.</summary>
        internal bool[] Finite = [];

        /// <summary>Whether each partition holds only zeros (of either sign).</summary>
        internal bool[] Zero = [];

        /// <summary>The largest magnitude in each partition (meaningful when it is finite).</summary>
        internal float[] MaxMagnitude = [];

        internal long Footprint => Raw.LongLength + (Wide.LongLength * sizeof(float));

        internal int ValueCount => Raw.Length / ValueBytes;

        private int ValueBytes => ValueBytesOf(Key);

        /// <summary>The footprint an entry for the key reaches once its buffers are allocated.</summary>
        internal static long FootprintOf(Key key) => key.Length + ((long)(key.Length / ValueBytesOf(key)) * sizeof(float));

        private static int ValueBytesOf(Key key) => key.Format == AcmConvolution.FormatFloat ? sizeof(float) : sizeof(ushort);

        /// <summary>
        /// Sizes the buffers for the key and partition layout; returns the change in footprint. Whenever the buffers
        /// or the layout change, the raw bytes and the widened values are all zero (so they still match each other in
        /// any layout) and the facts are the conservative ones (not zero, not finite). Unless
        /// <paramref name="keepValues"/>, the entry must be rebuilt before it is used.
        /// </summary>
        internal long Allocate(ReadOnlySpan<int> partitionBytes, bool keepValues = false)
        {
            var before = Footprint;
            var fresh = false;
            if (Raw.Length != Key.Length)
            {
                Raw = new byte[Key.Length];
                Wide = new float[Key.Length / ValueBytes];
                fresh = true;
            }

            if (fresh || !partitionBytes.SequenceEqual(PartitionBytes))
            {
                if (!fresh)
                {
                    // A partition's values are split real/imaginary at its own size: another layout reads them wrong.
                    Array.Clear(Raw);
                    Array.Clear(Wide);
                }

                PartitionBytes = partitionBytes.ToArray();
                Known = new bool[partitionBytes.Length];
                Finite = new bool[partitionBytes.Length];
                Zero = new bool[partitionBytes.Length];
                MaxMagnitude = new float[partitionBytes.Length];
                ValueOffsets = new int[partitionBytes.Length];
                for (int partition = 0, offset = 0; partition < partitionBytes.Length; partition++)
                {
                    ValueOffsets[partition] = offset;
                    offset += partitionBytes[partition] / ValueBytes;
                }

                Valid = false;
            }

            Valid &= keepValues;
            return Footprint - before;
        }

        /// <summary>Forgets the layout: the next refresh starts from zeros.</summary>
        internal void Invalidate() => Allocate([], keepValues: false);

        /// <summary>The first <paramref name="bins"/> real parts of a partition.</summary>
        internal ReadOnlySpan<float> Real(int partition, int bins) => Wide.AsSpan(ValueOffsets[partition], bins);

        /// <summary>The first <paramref name="bins"/> imaginary parts of a partition.</summary>
        internal ReadOnlySpan<float> Imaginary(int partition, int bins) =>
            Wide.AsSpan(ValueOffsets[partition] + (PartitionBytes[partition] / ValueBytes / 2), bins);

        /// <summary>Widens every partition of <see cref="Raw"/> again.</summary>
        internal void Rebuild()
        {
            var offset = 0;
            for (var partition = 0; partition < PartitionBytes.Length; partition++)
            {
                UpdatePartition(partition, offset);
                offset += PartitionBytes[partition];
            }

            Valid = true;
        }

        /// <summary>Widens one partition of <see cref="Raw"/> (after the job wrote it) and refreshes its facts.</summary>
        internal void UpdatePartition(int partition, int byteOffset)
        {
            var raw = Raw.AsSpan(byteOffset, PartitionBytes[partition]);
            var wide = Wide.AsSpan(byteOffset / ValueBytes, raw.Length / ValueBytes);
            AcmConvolution.Deinterleave(raw, Key.Format, wide);
            Known[partition] = true;

            // The largest magnitude orders as an integer, infinities and NaNs above every finite value, so it holds
            // the other two facts.
            var largest = AcmConvolution.MaxMagnitude(wide);
            Finite[partition] = float.IsFinite(largest);
            Zero[partition] = BitConverter.SingleToUInt32Bits(largest) == 0;
            MaxMagnitude[partition] = Finite[partition] ? largest : float.PositiveInfinity;
        }

    }
}
