// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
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
internal sealed class AcmSpectrumCache
{
    // Raw plus widened bytes of every entry together. The reverb of one game holds a few rings and filters of 1-2 MB
    // each; past this the least recently used idle entries go.
    internal const long DefaultBudgetBytes = 96L * 1024 * 1024;

    private readonly ConcurrentDictionary<Key, Entry> _entries = new();
    private readonly long _budgetBytes;
    private long _bytes;
    private long _clock;

    internal AcmSpectrumCache(long budgetBytes = DefaultBudgetBytes) => _budgetBytes = budgetBytes;

    internal static AcmSpectrumCache Shared { get; } = new();

    internal long Bytes => Interlocked.Read(ref _bytes);

    internal int Count => _entries.Count;

    /// <summary>History partitions of zeros whose mix the jobs skipped, since this cache was made.</summary>
    internal long ZeroPartitionsSkipped => Interlocked.Read(ref _zeroPartitionsSkipped);

    private long _zeroPartitionsSkipped;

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
    /// The entry for a range, locked for the caller, or null when another job holds it (the caller then works without
    /// the cache for this range). The caller must <see cref="Release"/> it.
    /// </summary>
    internal Entry? TryAcquire(Kind kind, ulong address, int length, uint format)
    {
        var key = new Key(kind, address, length, format);
        var entry = _entries.GetOrAdd(key, static k => new Entry(k));
        if (!Monitor.TryEnter(entry.Gate))
        {
            AcmReverbStats.Contended();
            return null;
        }

        if (entry.Evicted)
        {
            // Lost a race with eviction: this object is no longer in the table. Use it once, privately.
            entry.Valid = false;
        }

        entry.LastUse = Interlocked.Increment(ref _clock);
        return entry;
    }

    internal static void Release(Entry entry) => Monitor.Exit(entry.Gate);

    /// <summary>
    /// Makes the entry hold the guest bytes at its address: a compare when it is valid, else a read and a rebuild.
    /// False when the range cannot be read.
    /// </summary>
    internal bool Refresh(ICpuMemory memory, Entry entry, ReadOnlySpan<int> partitionBytes, out bool hit)
    {
        hit = false;
        if (entry.Valid && partitionBytes.SequenceEqual(entry.PartitionBytes))
        {
            if (memory.TryCompare(entry.Key.Address, entry.Raw, out var equal) && equal)
            {
                hit = true;
                return true;
            }
        }

        var grow = entry.Allocate(partitionBytes);
        if (grow != 0 && !entry.Evicted)
        {
            Interlocked.Add(ref _bytes, grow);
            TrimTo(_budgetBytes, entry);
        }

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
    /// False when the range cannot be read.
    /// </summary>
    internal bool RefreshRing(ICpuMemory memory, Entry entry, ReadOnlySpan<int> layout, int first, int count, out bool hit)
    {
        hit = true;
        var grow = entry.Allocate(layout, keepValues: true);
        if (grow != 0 && !entry.Evicted)
        {
            Interlocked.Add(ref _bytes, grow);
            TrimTo(_budgetBytes, entry);
        }

        var partitions = layout.Length;
        var partitionBytes = layout[0];
        while (count > 0)
        {
            var run = Math.Min(count, partitions - first);
            var offset = first * partitionBytes;
            var raw = entry.Raw.AsSpan(offset, run * partitionBytes);
            var address = entry.Key.Address + (ulong)offset;
            if (!memory.TryCompare(address, raw, out var equal) || !equal)
            {
                hit = false;
                if (!memory.TryRead(address, raw))
                {
                    // The bytes no longer match what was widened; start over on the next job.
                    entry.Allocate([], keepValues: false);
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

    private void TrimTo(long budget, Entry keep)
    {
        if (Interlocked.Read(ref _bytes) <= budget)
        {
            return;
        }

        foreach (var pair in _entries.OrderBy(static pair => pair.Value.LastUse))
        {
            if (Interlocked.Read(ref _bytes) <= budget)
            {
                return;
            }

            // An entry this thread holds (another range of the same job) stays.
            var victim = pair.Value;
            if (ReferenceEquals(victim, keep) || Monitor.IsEntered(victim.Gate) || !Monitor.TryEnter(victim.Gate))
            {
                continue;
            }

            try
            {
                if (_entries.TryRemove(new KeyValuePair<Key, Entry>(pair.Key, victim)))
                {
                    victim.Evicted = true;
                    victim.Valid = false;
                    Interlocked.Add(ref _bytes, -victim.Footprint);
                    victim.Drop();
                    AcmReverbStats.Evicted();
                }
            }
            finally
            {
                Monitor.Exit(victim.Gate);
            }
        }
    }

    internal void Clear()
    {
        foreach (var pair in _entries)
        {
            lock (pair.Value.Gate)
            {
                if (_entries.TryRemove(pair))
                {
                    pair.Value.Evicted = true;
                    pair.Value.Valid = false;
                    Interlocked.Add(ref _bytes, -pair.Value.Footprint);
                    pair.Value.Drop();
                }
            }
        }
    }

    internal sealed class Entry
    {
        internal Entry(Key key) => Key = key;

        internal Key Key { get; }

        internal object Gate { get; } = new();

        internal long LastUse;

        internal bool Valid;

        internal bool Evicted;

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

        private int ValueBytes => Key.Format == AcmConvolution.FormatFloat ? sizeof(float) : sizeof(ushort);

        /// <summary>
        /// Sizes the buffers for the key and partition layout; returns the change in footprint. Fresh buffers are all
        /// zero, so the widened values still match the raw bytes, and the facts are the conservative ones (not zero,
        /// not finite). Unless <paramref name="keepValues"/>, the entry must be rebuilt before it is used.
        /// </summary>
        internal long Allocate(ReadOnlySpan<int> partitionBytes, bool keepValues = false)
        {
            var before = Footprint;
            if (Raw.Length != Key.Length)
            {
                Raw = new byte[Key.Length];
                Wide = new float[Key.Length / ValueBytes];
            }

            if (!partitionBytes.SequenceEqual(PartitionBytes))
            {
                PartitionBytes = partitionBytes.ToArray();
                Finite = new bool[partitionBytes.Length];
                Zero = new bool[partitionBytes.Length];
                MaxMagnitude = new float[partitionBytes.Length];
                ValueOffsets = new int[partitionBytes.Length];
                for (int partition = 0, offset = 0; partition < partitionBytes.Length; partition++)
                {
                    ValueOffsets[partition] = offset;
                    offset += partitionBytes[partition] / ValueBytes;
                }
            }

            Valid &= keepValues;
            return Footprint - before;
        }

        /// <summary>The first <paramref name="bins"/> real parts of a partition.</summary>
        internal ReadOnlySpan<float> Real(int partition, int bins) => Wide.AsSpan(ValueOffsets[partition], bins);

        /// <summary>The first <paramref name="bins"/> imaginary parts of a partition.</summary>
        internal ReadOnlySpan<float> Imaginary(int partition, int bins) =>
            Wide.AsSpan(ValueOffsets[partition] + (PartitionBytes[partition] / ValueBytes / 2), bins);

        internal void Drop()
        {
            Raw = [];
            Wide = [];
        }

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

            Finite[partition] = AcmConvolution.IsFiniteSpectrum(raw, Key.Format);
            Zero[partition] = AcmConvolution.IsZero(wide);
            MaxMagnitude[partition] = Finite[partition] ? AcmConvolution.MaxMagnitude(wide) : float.PositiveInfinity;
        }

    }
}
