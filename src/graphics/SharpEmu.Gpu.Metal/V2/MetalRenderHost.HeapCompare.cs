// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// One compare of a heap view's records for both of their readers. The revalidation of the entries (RevalidateHeapRegion)
// and the record scan (ScanWrittenRecords) each read a view's records from guest memory at every heap memory epoch, and
// compared them with copies of their own: the entries' words, one by one, and the scan's. The scan's copy covers every
// record of the view, so while the entries' words are known to be the same as the scan's, one compare of guest memory
// with that copy answers both: a record it finds unchanged is unchanged for its entries too. One title's heap
// is a few megabytes of records, compared some 60 times a frame, and hardly any compare finds a changed record.
//
// What makes the one compare stand for the entries' own:
//  * EntriesSynced is set only by SyncHeapEntries, which has looked at every entry of the view, and dropped by whatever
//    gives an entry words or the scan a copy on other terms (a revalidation of its own, a new baseline, a longer view).
//  * An entry made in between reads its record itself (AddHeapEntry). When those are not the scan's words, it is listed
//    (Unsynced) and compared with them at the next compare, changed record or not.
//  * A record found changed gives its new words to its entries first, then to the scan's copy, then to the scan.
//  * What a compare of unchanged words also did, another try for an entry that had no texture, is made for the entries
//    listed as such (HeapArrayEntries.Unresolved) every time.
// A view whose bytes a GPU write may still own takes the two compares, which wait for the write or leave the record.
internal sealed partial class MetalRenderHost
{
    // SHARPEMU_METAL_V2_HEAP_ONE_COMPARE=0: the entries and the record scan compare the records separately, as before.
    // =verify (diagnostic; =sample: after one in 61) compares the entries with their records again after each such compare,
    // and counts and names the ones it missed.
    private static readonly string? HeapOneCompareSetting = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_ONE_COMPARE");

    // Tests set them.
    internal bool HeapOneCompareEnabled { get; set; } = HeapOneCompareSetting != "0";
    internal int HeapOneCompareVerify { get; set; } = HeapOneCompareSetting switch { "verify" => 1, "sample" => 61, _ => 0 };

    // Tests: an entry whose words are not the scan's is forgotten, for the verify mode to find.
    internal bool HeapForgetsUnsyncedForTest { get; set; }

    // Report counters (worker): compares made once for both readers, those that found a changed record, those that had to
    // copy the records first, those left to the separate compares because a GPU write may own a byte, every due compare of
    // a scanned view made twice, entries compared with the scan's copy on their own, and what the verify mode found missed.
    // The ticks are the worker's time in the compares made once, with what they found resolved.
    internal long HeapCompareTicks;
    internal long HeapCompares, HeapComparesChanged, HeapComparesCopied, HeapComparesApart, HeapComparesTwice, HeapEntriesResynced,
        HeapCompareMissed;
    private long _heapCompareSample;

    // A resolve can write guest memory (an image published over the records), so the records are compared again after one,
    // at most this many times: the guest may be writing them all along, and the next epoch compares them again.
    private const int HeapCompareRounds = 4;

    private readonly List<int> _heapChangedRecords = [];
    private readonly List<HeapEntry> _heapRetryEntries = [];

    // Compares a held view's records once for its entries and the record scan, when due for either. False when the view has
    // to take the two compares.
    private bool TryCompareHeapRecordsOnce(BindlessHeapViewTable.Region region, HeapRegionEntries entries, ulong serial, long frame, bool due)
    {
        if (!HeapOneCompareEnabled || !HeapBulkReadsActive || !_heapRecordScans.TryGetValue(region, out var scan) ||
            !scan.EntriesSynced || !ScanCovers(scan, region))
        {
            return false;
        }

        var attempt = (frame, HeapEpochEnabled ? _heapMemoryEpoch : 0, region.Heap, region.View);
        if (!due && scan.LastAttempt == attempt)
        {
            return true;
        }

        var rescan = scan.LastAttempt is { } previous && previous.Frame == frame;
        var found = false;
        var begun = System.Diagnostics.Stopwatch.GetTimestamp();
        for (var round = 0; round < HeapCompareRounds; round++)
        {
            if (!TryFindChangedRecords(scan, region, frame, first: round == 0 && !rescan))
            {
                HeapCompareTicks += System.Diagnostics.Stopwatch.GetTimestamp() - begun;
                HeapComparesApart++;
                return false;
            }

            if (_heapChangedRecords.Count == 0)
            {
                break;
            }

            found = true;
            TakeChangedRecords(scan, region, rescan);
        }

        HeapCompareTicks += System.Diagnostics.Stopwatch.GetTimestamp() - begun;
        HeapCompares++;
        HeapComparesChanged += found ? 1 : 0;
        HeapRescans += rescan ? 1 : 0;
        CompareUnsyncedEntries(scan, region);
        RetryUnresolvedHeapEntries(entries);
        scan.LastAttempt = attempt;
        entries.ValidatedSerial = serial;
        entries.ValidatedEpoch = _heapMemoryEpoch;
        if (HeapOneCompareVerify != 0 && ++_heapCompareSample % HeapOneCompareVerify == 0)
        {
            VerifyHeapCompare(scan, region, entries);
        }

        return true;
    }

    // Whether the scan's copy is of the records the view holds now, one packed descriptor after the other.
    private static bool ScanCovers(HeapRecordScan scan, BindlessHeapViewTable.Region region)
    {
        var heap = region.Heap;
        return heap.PointeeOffset is null && scan.View == region.View && scan.Heap.Base == heap.Base &&
            scan.Heap.DescriptorBytes == heap.DescriptorBytes && scan.Heap.R128 == heap.R128 &&
            region.View.Records != 0 && region.View.Stride == heap.DescriptorBytes &&
            scan.Words.Length == (long)region.View.Records * heap.DescriptorBytes && scan.Scratch.Length == scan.Words.Length;
    }

    // The records whose bytes are no longer the scan's copy, with their bytes in its scratch; false when a GPU write may
    // still own some of the bytes. first: the frame's first compare of the view.
    private bool TryFindChangedRecords(HeapRecordScan scan, BindlessHeapViewTable.Region region, long frame, bool first)
    {
        _heapChangedRecords.Clear();
        var address = region.View.DescriptorAddress(region.Heap, 0);
        var size = (ulong)scan.Words.Length;
        if (!HeapBytesAreMemorys(address, size))
        {
            // What a read of the records returns is not only what memory holds: read as the scan reads them.
            if (!TryReadResidentGuestBytes(address, scan.Scratch, clean: true))
            {
                return false;
            }

            HeapComparesCopied++;
            CollectChangedRecords(scan.Words, scan.Scratch, (int)region.Heap.DescriptorBytes, 0, _heapChangedRecords);
            return true;
        }

        var watch = HeapWatchOf(scan, address, size);
        if (watch is not null)
        {
            return TryFindChangedWatchedRecords(watch, scan, region, frame, first);
        }

        return TryCompareHeapBytes(scan, region, 0, scan.Words.Length);
    }

    // Whether a read of these bytes returns what guest memory holds: no image the GPU wrote owns one, no recorded GPU write
    // is on its way to one, and no command-processor write or label is held over one (the refusals and the overlays of
    // TryReadResidentGuestBytes; the labels asked exactly, as TryCompareResidentGuestBytes takes any range this long for
    // one that may hold a label).
    private bool HeapBytesAreMemorys(ulong address, ulong size)
    {
        if (_backing.SingleCopy is { ReleasedChunks: > 0 } || _imageCache.HasGpuModifiedImageBytes(address, size) ||
            (_gpuWrites.MayCover(address, size) && _gpuWrites.PendingSerial(address, size, CompletedSerial) != 0))
        {
            return false;
        }

        var completed = _completedSerialReader ??= () => CompletedSerial;
        return _cpOverlay.Coverage(address, size, completed) == MetalOverlayCoverage.None &&
            _labelOverlay.Coverage(address, size, completed) == MetalOverlayCoverage.None;
    }

    // The bytes compared at a time: what a view's memory is contiguous over, as a rule, and what is copied when they differ.
    private const int HeapCompareBlockBytes = 64 << 10;

    // A block looked at: memory holds the scan's copy, holds something else (the scratch has it), or is not one run of the backing.
    private enum HeapBlock : byte { Same, Differs, Apart }

    // The view being compared, for the threads that share it (CompareHeapBlock).
    private ulong _heapBlocksAddress;
    private HeapRecordScan? _heapBlocksScan;
    private (int From, int To) _heapBlocksRange;
    private HeapBlock[] _heapBlocks = [];
    private Action<int>? _compareHeapBlock;
    private readonly MetalCompareCrew _heapCompareCrew = new("SharpEmu heap compare");

    // Compares bytes [from, to) of a view, whole records, with the scan's copy where they lie in memory. Only a block that
    // differs is copied, and its records are looked for in the copy: the guest may be writing them. A title's texture heap is a
    // few megabytes, compared a dozen times a frame, so a large one is shared with a few threads that do nothing else: what
    // they read was written before this call, and nothing changes the scan's copy until all of them are done.
    private bool TryCompareHeapBytes(HeapRecordScan scan, BindlessHeapViewTable.Region region, int from, int to)
    {
        var count = (to - from + HeapCompareBlockBytes - 1) / HeapCompareBlockBytes;
        if (_heapBlocks.Length < count)
        {
            _heapBlocks = new HeapBlock[count];
        }

        _heapBlocksAddress = region.View.DescriptorAddress(region.Heap, 0);
        _heapBlocksScan = scan;
        _heapBlocksRange = (from, to);
        // Fewer blocks than these are done before a thread has woken.
        var helpers = count >= HeapCompareSharedBlocks ? SharpEmu.HLE.Diagnostics.LiveSwitches.HeapCompareThreads.Value : 0;
        _heapCompareCrew.Run(count, helpers, _compareHeapBlock ??= CompareHeapBlock);
        _heapBlocksScan = null;

        var recordBytes = (int)region.Heap.DescriptorBytes;
        for (var block = 0; block < count; block++)
        {
            if (_heapBlocks[block] == HeapBlock.Same)
            {
                continue;
            }

            var at = from + (block * HeapCompareBlockBytes);
            var length = Math.Min(HeapCompareBlockBytes, to - at);
            var read = scan.Scratch.AsSpan(at, length);
            if (_heapBlocks[block] == HeapBlock.Apart && !_backing.TryReadBacking(_heapBlocksAddress + (ulong)at, read))
            {
                return false;
            }

            CollectChangedRecords(scan.Words.AsSpan(at, length), read, recordBytes, at / recordBytes, _heapChangedRecords);
        }

        return true;
    }

    private const int HeapCompareSharedBlocks = 8;

    private void CompareHeapBlock(int block)
    {
        var scan = _heapBlocksScan!;
        var at = _heapBlocksRange.From + (block * HeapCompareBlockBytes);
        var length = Math.Min(HeapCompareBlockBytes, _heapBlocksRange.To - at);
        _heapBlocks[block] = !HoldsMemory(_heapBlocksAddress + (ulong)at, scan.Words.AsSpan(at, length), scan.Scratch.AsSpan(at, length), out var same)
            ? HeapBlock.Apart
            : same ? HeapBlock.Same : HeapBlock.Differs;
    }

    // Whether memory holds these bytes, compared in place, with a copy of memory's when it does not; false when the range is
    // not one run of the backing.
    private unsafe bool HoldsMemory(ulong address, ReadOnlySpan<byte> held, Span<byte> read, out bool same)
    {
        same = false;
        if (!_backing.TryEnterBackingAliasAccess())
        {
            return false;
        }

        try
        {
            if (!_backing.TryResolveBackingAlias(address, (ulong)held.Length, out var alias))
            {
                return false;
            }

            var bytes = new ReadOnlySpan<byte>((void*)alias, held.Length);
            same = bytes.SequenceEqual(held);
            if (!same)
            {
                bytes.CopyTo(read);
            }

            return true;
        }
        finally
        {
            _backing.ExitBackingAliasAccess();
        }
    }

    // Adds the records of recordBytes that differ, numbered from first: whole pages of equal bytes are passed over at once.
    internal static void CollectChangedRecords(ReadOnlySpan<byte> before, ReadOnlySpan<byte> now, int recordBytes, int first, List<int> changed)
    {
        const int blockBytes = 4096;
        var step = Math.Max(blockBytes / recordBytes, 1) * recordBytes;
        for (var block = 0; block < now.Length; block += step)
        {
            var length = Math.Min(step, now.Length - block);
            if (before.Slice(block, length).SequenceEqual(now.Slice(block, length)))
            {
                continue;
            }

            for (var record = block; record < block + length; record += recordBytes)
            {
                if (!before.Slice(record, recordBytes).SequenceEqual(now.Slice(record, recordBytes)))
                {
                    changed.Add(first + record / recordBytes);
                }
            }
        }
    }

    // Each changed record's new words, given to its entries as a revalidation gives them, and to the record scan.
    private void TakeChangedRecords(HeapRecordScan scan, BindlessHeapViewTable.Region region, bool rescan)
    {
        var size = (int)region.Heap.DescriptorBytes;
        foreach (var record in _heapChangedRecords)
        {
            var now = scan.Scratch.AsSpan(record * size, size);
            var words = MemoryMarshal.Cast<byte, uint>(now);
            var index = region.View.First + (uint)record;
            HeapRescanChanged += rescan ? 1 : 0;
            for (var slot = 0; slot < BindlessHeap.ImageKinds.Length; slot++)
            {
                if (_heapEntries.TryGetValue((slot, index), out var entry))
                {
                    _ = RevalidateHeapEntry(entry, words);
                }
            }

            now.CopyTo(scan.Words.AsSpan(record * size, size));
            ResolveWrittenRecord(region, (uint)record, words);
        }

        _heapChangedRecords.Clear();
    }

    // The entries made from words the scan has not seen, compared with the scan's copy, which is what memory holds.
    private void CompareUnsyncedEntries(HeapRecordScan scan, BindlessHeapViewTable.Region region)
    {
        // A resolve can make no entry of its own, but may remove one: RevalidateHeapEntry looks.
        for (var position = 0; position < scan.Unsynced.Count; position++)
        {
            HeapEntriesResynced++;
            var entry = scan.Unsynced[position];
            _ = RevalidateHeapEntry(entry, ScanWordsOf(scan, region, entry));
        }

        scan.Unsynced.Clear();
    }

    // The scan's words of an entry's record; none past the view's records, as a read of the record gives none.
    private static ReadOnlySpan<uint> ScanWordsOf(HeapRecordScan scan, BindlessHeapViewTable.Region region, HeapEntry entry)
    {
        var size = (int)region.Heap.DescriptorBytes;
        return region.Holds(entry.Index)
            ? MemoryMarshal.Cast<byte, uint>(scan.Words.AsSpan((int)(entry.Index - region.View.First) * size, size))
            : [];
    }

    // Whether the entry holds these words of its record. An R128 T# is its four words; the rest of the entry's are zero.
    private static bool HoldsHeapWords(HeapEntry entry, ReadOnlySpan<uint> words)
    {
        var held = entry.Words.AsSpan();
        return words.Length == 4 && held.Length == 8
            ? held[..4].SequenceEqual(words) && !held[4..].ContainsAnyExcept(0u)
            : held.SequenceEqual(words);
    }

    // After the two separate compares: which entries hold the scan's words. From here on one compare serves both.
    private void SyncHeapEntries(BindlessHeapViewTable.Region region, HeapRegionEntries entries)
    {
        if (!HeapOneCompareEnabled || !HeapBulkReadsActive || !_heapRecordScans.TryGetValue(region, out var scan) ||
            scan.EntriesSynced || !ScanCovers(scan, region))
        {
            return;
        }

        scan.Unsynced.Clear();
        foreach (var entry in entries.Order)
        {
            if (!HoldsHeapWords(entry, ScanWordsOf(scan, region, entry)))
            {
                scan.Unsynced.Add(entry);
            }
        }

        scan.EntriesSynced = true;
    }

    // An entry just read its record itself.
    private void NoteHeapEntryRead(BindlessHeapViewTable.Region region, HeapEntry entry)
    {
        if (_heapRecordScans.TryGetValue(region, out var scan) && scan.EntriesSynced && !HeapForgetsUnsyncedForTest &&
            !(ScanCovers(scan, region) && HoldsHeapWords(entry, ScanWordsOf(scan, region, entry))))
        {
            scan.Unsynced.Add(entry);
        }
    }

    // SHARPEMU_METAL_V2_HEAP_ONE_COMPARE=verify: every entry's record read as a revalidation reads it. A record that is no
    // longer the scan's copy either was written since the compare, and the next one finds it.
    private void VerifyHeapCompare(HeapRecordScan scan, BindlessHeapViewTable.Region region, HeapRegionEntries entries)
    {
        Span<uint> words = stackalloc uint[8];
        foreach (var entry in entries.Order.ToArray())
        {
            if (entry.Region is null || !_heapEntries.TryGetValue((entry.Slot, entry.Index), out var current) || !ReferenceEquals(current, entry))
            {
                continue;
            }

            var read = words[..ReadHeapRecord(entry, words)];
            var same = read.SequenceEqual(entry.Words);
            var retry = same && !entry.Resolved && entry.Failure != HeapFailure.Permanent &&
                HeapRecordClass(entry, read) != ImageNumericClass.Unsupported && entry.Owner?.Unresolved.Contains(entry) != true;
            if ((same && !retry) || (!same && !HoldsScanWords(ScanWordsOf(scan, region, entry), read)))
            {
                continue;
            }

            if (HeapCompareMissed++ < 32)
            {
                Console.Error.WriteLine($"[METAL-V2][HEAP-COMPARE] missed: {(same ? "retry" : "words")} slot={entry.Slot} index={entry.Index} " +
                    $"record=0x{region.View.DescriptorAddress(region.Heap, entry.Index - region.View.First):X} resolved={entry.Resolved} failure={entry.Failure}");
            }

            entry.Words = read.ToArray();
            ResolveHeapEntry(entry);
        }

        static bool HoldsScanWords(ReadOnlySpan<uint> scanned, ReadOnlySpan<uint> read) =>
            scanned.Length <= read.Length && scanned.SequenceEqual(read[..scanned.Length]);
    }

    // Files an entry that has just been resolved, or was not, for the retries every compare makes: one that could resolve
    // later although its words stay as they are (RetryFailedHeapEntry).
    private static void NoteHeapEntryResolution(HeapEntry entry, bool retriable)
    {
        if (entry.Owner is not { } owner)
        {
            return;
        }

        if (retriable)
        {
            owner.Unresolved.Add(entry);
        }
        else
        {
            owner.Unresolved.Remove(entry);
        }
    }

    private string FormatHeapCompareCounters() => string.Create(System.Globalization.CultureInfo.InvariantCulture,
        $"compares={Interlocked.Exchange(ref HeapCompares, 0)} compares_changed={Interlocked.Exchange(ref HeapComparesChanged, 0)} " +
        $"compares_copied={Interlocked.Exchange(ref HeapComparesCopied, 0)} compares_apart={Interlocked.Exchange(ref HeapComparesApart, 0)} " +
        $"compare_us={TakeMicroseconds(ref HeapCompareTicks)} " +
        $"compares_twice={Interlocked.Exchange(ref HeapComparesTwice, 0)} " +
        $"resynced={Interlocked.Exchange(ref HeapEntriesResynced, 0)} " +
        $"compare_missed_total={HeapCompareMissed}");
}
