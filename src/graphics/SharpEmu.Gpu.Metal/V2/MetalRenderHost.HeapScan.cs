// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Guest-written heap records (upstream's ScanWrittenRecords / ResolveWrittenRecord / IsScanOnly, 3b5896ee4, 8ebfb64fc,
// d06586e7f): each held image view's records are compared with the words the scan last saw, once per frame and once per
// heap memory epoch (a submission began, a guest-label wait or rewind passed, a command write landed on held records), and a
// record whose T# the guest wrote is resolved through the image class of its own type before any shader marks it. So a
// texture streamed into the heap is read by the first draw that samples it, instead of null until a submission completes
// and its mark is read back. A new or moved view of several records takes its current records as the baseline: those
// resolve when a shader marks them, as before, so a table of thousands of textures does not create an image for each.
// Cost: one read and one compare of the view's descriptor bytes (at most Records * DescriptorBytes, the view table
// capping Records) per view, frame and epoch; a record is resolved only when its words changed. Once the view holds
// entries, that compare is theirs too (MetalRenderHost.HeapCompare.cs), and a large view that stays where it is makes it
// only over the pages something wrote (MetalRenderHost.HeapWatch.cs). All of it runs on the worker, which owns every heap
// field.
internal sealed partial class MetalRenderHost
{
    // SHARPEMU_METAL_V2_HEAP_SCAN=0: written records wait for a shader's mark, as before the scan.
    internal static readonly bool HeapScanConfigured =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_SCAN") != "0";

    // Tests set it.
    internal bool HeapScanEnabled { get; set; } = HeapScanConfigured;

    private sealed class HeapRecordScan
    {
        public (long Frame, long Epoch, BindlessHeapDescriptor Heap, HeapView View)? LastAttempt;
        public BindlessHeapDescriptor Heap;
        public HeapView View;
        public byte[] Words = [];
        public byte[] Scratch = [];
        // In a view whose records hold pointers: where each one leads, and the pointer epoch it was read in.
        public ulong[] Pointees = [];
        public long PointerEpoch;
        // The view's entries hold the words above, but for the listed ones (MetalRenderHost.HeapCompare.cs).
        public bool EntriesSynced;
        public readonly List<HeapEntry> Unsynced = [];
        // The page watch of the records, once they have stayed where they are for a while (MetalRenderHost.HeapWatch.cs).
        public MetalHeapRecordWatch.View? Watch;
        public int SettledCompares;
        // The order points of the stream's queue the last compare of the whole view stands for, and the write log and the count
        // of the host's stores it began with; the bytes whose stores are counted (MetalRenderHost.HeapOrderPoints.cs).
        public (long Position, ulong Writes, long Stores) Compared;
        public (ulong Start, ulong End) StoreRange;
        public readonly List<HeapWatchSuspect> Suspects = [];
    }

    private readonly Dictionary<BindlessHeapViewTable.Region, HeapRecordScan> _heapRecordScans =
        new(ReferenceEqualityComparer.Instance);

    // Every mark the shaders have set so far (kept until a run gives its elements up): an element the scan made stops being
    // the scan's once a shader has read its record.
    private uint[] _heapShaderMarks = [];

    // Report counters (worker): records the scan resolved, scan-made elements that waited for a shader because their lookup
    // would replace a GPU-written image, scan-made elements dropped because their record stopped resolving, scans that
    // found the view's bytes owned by a GPU write (skipped until the next epoch), and compares of a view inside one frame
    // (a new epoch) and the records they found changed.
    internal long HeapWrittenEntries, HeapWrittenDeferred, HeapWrittenDropped, HeapScanGpuDirty, HeapRescans, HeapRescanChanged;

    private static readonly int HeapTwoDimensionalSlot = Array.FindIndex(BindlessHeap.ImageClasses, static heapClass =>
        heapClass is { Dimension: ImageDimension.Dim2D, Cube: false, Compare: false });

    private static readonly int HeapCubeSlot = Array.FindIndex(BindlessHeap.ImageClasses, static heapClass =>
        heapClass is { Cube: true, Compare: false });

    // The image class that reads a T# of its own type, or -1 for types the heap has no plain class for.
    internal static int WrittenRecordSlot(ReadOnlySpan<uint> words) => words.Length < 4 ? -1 : GuestImageFormat.ImageTypeOf(words) switch
    {
        GuestImageFormat.ImageType1D => BindlessHeap.OneDimensionalSlot,
        GuestImageFormat.ImageType2D => HeapTwoDimensionalSlot,
        GuestImageFormat.ImageType2DArray => BindlessHeap.VolumeLayerSlot,
        GuestImageFormat.ImageType3D => BindlessHeap.VolumeSlot,
        GuestImageFormat.ImageTypeCube => HeapCubeSlot,
        _ => -1,
    };

    // Compares the view's records with the words this scan last saw and resolves each record whose T# changed.
    private void ScanWrittenRecords(BindlessHeapViewTable.Region region, long frame)
    {
        if (!_heapRecordScans.TryGetValue(region, out var scan))
        {
            scan = new HeapRecordScan();
            _heapRecordScans.Add(region, scan);
            _heapSpansDirty = true;
        }

        var heap = region.Heap;
        var view = region.View;
        // A new memory epoch is a new attempt inside the frame too (with the epoch off, SHARPEMU_METAL_V2_HEAP_EPOCH=0, a
        // view is scanned once a frame).
        var attempt = (frame, HeapEpochEnabled ? _heapMemoryEpoch : 0, heap, view);
        if (scan.LastAttempt == attempt)
        {
            return;
        }

        var rescan = scan.LastAttempt is { } previous && previous.Frame == frame && previous.Heap == heap && previous.View == view;
        scan.LastAttempt = attempt;
        var size = (int)heap.DescriptorBytes;
        var records = (int)view.Records;
        if (records == 0 || size == 0)
        {
            return;
        }

        var bytes = records * size;
        if (scan.Scratch.Length != bytes)
        {
            scan.Scratch = new byte[bytes];
        }

        // The records are where they were (same heap address, stride and field) unless the view is new or moved. A new
        // or moved view of several records takes its current records as the baseline; a single record's index is known, so
        // it counts as written. A view that grew or shrank compares the records it shares, and the records it gained count
        // as written (a texture heap grows as the guest streams textures in).
        var sameRecords = scan.Words.Length != 0 && scan.Heap.Base == heap.Base && scan.View.Stride == view.Stride &&
            scan.View.FieldOffset == view.FieldOffset && scan.Heap.DescriptorBytes == heap.DescriptorBytes;
        var next = scan.Scratch.AsSpan();
        // Only bytes no recorded GPU write may still own: the scan never waits for the GPU. A view whose bytes a GPU write
        // owns is skipped until the next epoch; its records resolve when a shader marks them, as before the scan.
        if (heap.PointeeOffset is not null)
        {
            // Inside a frame, with the same view, only the descriptors behind the pointers may have changed.
            var reusePointers = rescan && scan.PointerEpoch == _heapPointerEpoch;
            scan.PointerEpoch = _heapPointerEpoch;
            if (scan.Pointees.Length != records)
            {
                Array.Resize(ref scan.Pointees, records);
                _heapPointeeSpansDirty = true;
            }

            for (var record = 0; record < records; record++)
            {
                var address = scan.Pointees[record];
                if (!reusePointers || address == UnreadableHeapPointer)
                {
                    var current = ReadHeapPointee(heap, view, (uint)record, waitForWrites: false);
                    if (address != current)
                    {
                        address = scan.Pointees[record] = current;
                        _heapPointeeSpansDirty = true;
                    }
                }

                var words = next.Slice(record * size, size);
                if (address is 0 or UnreadableHeapPointer || !TryReadResidentGuestBytes(address, words, clean: true))
                {
                    words.Clear();
                }
            }
        }
        else if (view.Stride == (uint)size)
        {
            if (!TryReadResidentGuestBytes(view.DescriptorAddress(heap, 0), next, clean: true))
            {
                HeapScanGpuDirty++;
                return;
            }
        }
        else
        {
            for (var record = 0; record < records; record++)
            {
                var words = next.Slice(record * size, size);
                if (!TryReadResidentGuestBytes(view.DescriptorAddress(heap, (uint)record), words, clean: true))
                {
                    HeapScanGpuDirty++;
                    // Compares as it was: the record waits for the next epoch or a shader's mark.
                    if (sameRecords && (record + 1) * size <= scan.Words.Length)
                    {
                        scan.Words.AsSpan(record * size, size).CopyTo(words);
                    }
                    else
                    {
                        words.Clear();
                    }
                }
            }
        }

        // The entries are looked at again before they share this copy.
        scan.EntriesSynced &= sameRecords && scan.Words.Length == bytes;
        if (!sameRecords)
        {
            // The last compare was of the records at the old place, and the host's stores were counted there.
            scan.Compared = default;
            scan.Words = records > 1 ? next.ToArray() : new byte[bytes];
        }
        else if (scan.Words.Length != bytes)
        {
            var resized = new byte[bytes];
            scan.Words.AsSpan(0, Math.Min(scan.Words.Length, bytes)).CopyTo(resized);
            scan.Words = resized;
        }

        scan.Heap = heap;
        scan.View = view;
        if (rescan)
        {
            HeapRescans++;
        }

        // Most compares find no record changed: one compare of the whole view first.
        if (next.SequenceEqual(scan.Words))
        {
            return;
        }

        // Resolves can remove an entry or add one at this index: the entries that existed before this scan, in record order.
        var held = _heapRegionEntries.TryGetValue(region, out var entries) ? entries.Order.ToArray() : [];
        var heldIndex = 0;
        var last = scan.Words.AsSpan();
        for (var record = 0; record < records; record++)
        {
            var before = last.Slice(record * size, size);
            var now = next.Slice(record * size, size);
            if (before.SequenceEqual(now))
            {
                continue;
            }

            if (rescan)
            {
                HeapRescanChanged++;
            }

            var words = MemoryMarshal.Cast<byte, uint>(now);
            var index = view.First + (uint)record;
            while (heldIndex < held.Length && held[heldIndex].Index <= index)
            {
                var entry = held[heldIndex++];
                if (entry.Index == index)
                {
                    RevalidateHeapEntryWords(entry, words);
                }
            }

            now.CopyTo(before);
            ResolveWrittenRecord(region, (uint)record, words);
        }
    }

    // An entry whose record the scan found changed is resolved again with the new words at once.
    private void RevalidateHeapEntryWords(HeapEntry entry, ReadOnlySpan<uint> words)
    {
        if (entry.Region is null || !_heapEntries.TryGetValue((entry.Slot, entry.Index), out var current) || !ReferenceEquals(current, entry))
        {
            return;
        }

        // An R128 T# is its four words; the rest of the T# is zero.
        Span<uint> full = stackalloc uint[8];
        full.Clear();
        words[..Math.Min(words.Length, 8)].CopyTo(full);
        if (entry.Region.Heap.R128)
        {
            full[4..].Clear();
        }

        var read = entry.Slot >= BindlessHeap.ImageKinds.Length ? full[..Math.Min(words.Length, 4)] : full;
        if (read.SequenceEqual(entry.Words) &&
            (entry.Resolved || entry.Slot >= BindlessHeap.ImageKinds.Length || HeapRecordClass(entry, read) == ImageNumericClass.Unsupported))
        {
            return;
        }

        entry.Words = read.ToArray();
        ResolveHeapEntry(entry);
    }

    private void ResolveWrittenRecord(BindlessHeapViewTable.Region region, uint record, ReadOnlySpan<uint> words)
    {
        var slot = WrittenRecordSlot(words);
        var index = region.View.First + record;
        if (slot < 0 || !region.Holds(index) || _heapEntries.ContainsKey((slot, index)))
        {
            return;
        }

        // An R128 T# is its four words; the rest of the T# is zero.
        var full = new uint[8];
        words[..Math.Min(words.Length, region.Heap.R128 ? 4 : 8)].CopyTo(full);
        var numericClass = ResourceMaterializer.HeapImageNumericClass(full, region.Heap.R128);
        if (numericClass == ImageNumericClass.Unsupported || (numericClass != ImageNumericClass.Float && !BindlessHeap.HoldsIntegers(slot)))
        {
            return;
        }

        // Only a T# the image cache can make an image of now: an unfilled record, a texture whose memory is not mapped yet,
        // or words that are not a T# a sample could read wait for a shader to mark it, as before.
        TextureRequestResolution resolution;
        try
        {
            using (ImageRequestBuilders.RejectInvalidDescriptors())
            {
                resolution = ImageRequestBuilders.Texture(full, HeapImageShape(slot, numericClass, region.Heap.R128));
            }
        }
        catch (TextureDescriptorRejectedException)
        {
            return;
        }

        if (!_imageCache.CanMakeImageOf(resolution.Request))
        {
            return;
        }

        _heapMarked[slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(index >> 5)] |= 1u << (int)(index & 31);
        var entry = AddHeapEntry(slot, index, region, written: true);
        HeapWrittenEntries++;
        if (!entry.Resolved)
        {
            RemoveWrittenEntry(entry);
        }
    }

    // Whether only the record scan asked for the element: no shader has marked its record yet. Once one has, the element is
    // the shaders' as any marked one (it is no longer dropped when its record stops resolving).
    private bool IsScanOnly(HeapEntry entry)
    {
        if (!entry.Written)
        {
            return false;
        }

        var word = entry.Slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(entry.Index >> 5);
        if (word < _heapShaderMarks.Length && (_heapShaderMarks[word] & (1u << (int)(entry.Index & 31))) != 0)
        {
            entry.Written = false;
        }

        return entry.Written;
    }

    // A written entry whose record no longer resolves (the guest put words there that name no texture, or unmapped it) is
    // dropped: no shader asked for it, so it would only be read again every compare. A shader that reads the record marks
    // it as before.
    private void RemoveWrittenEntry(HeapEntry entry)
    {
        var key = (entry.Slot, entry.Index);
        if (!_heapEntries.TryGetValue(key, out var current) || !ReferenceEquals(current, entry))
        {
            return;
        }

        _heapEntries.Remove(key);
        HeapWrittenDropped++;
        DetachHeapEntry(entry);
        if (entry.Region is { } region && _heapRegionEntries.TryGetValue(region, out var entries))
        {
            entries.Order.Remove(entry);
            RemoveFromHeapArray(entry);
        }

        _heapMarked[entry.Slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(entry.Index >> 5)] &= ~(1u << (int)(entry.Index & 31));
        // The element reads null again, and its class is that of what the other arrays hold at the index.
        ForgetPendingHeapPublish(key);
        WriteHeapImage(entry.Slot, entry.Index, 0);
    }

    // Tests: the heap elements held (marked and scan-made).
    internal int HeapEntryCount => _heapEntries.Count;
}
