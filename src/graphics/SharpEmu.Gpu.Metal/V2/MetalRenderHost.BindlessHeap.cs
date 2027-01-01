// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// The bindless heap (see BindlessHeap): a program that reads an image or sampler from a heap V# at a record only its
// shader knows reads it through an element table, one 8-byte handle (a gpuResourceID) per element and heap array,
// slot-major (Gen5MslArgumentLayout.HeapElementsPerArray), the arrays Vulkan keeps in descriptor set 1. Every element starts null: a zero
// image handle, which the shader reads as zeros without touching a texture, or the null sampler. Each heap view of a draw
// (a heap V# and the offset of a descriptor in its records) holds a run of elements (BindlessHeapViewTable), which the
// draw's shader data names. The shader marks each element it reads in a feedback bitset; once a submission completes,
// the host reads the record's T# or S# from guest memory and writes its texture or sampler. The records of a view are read
// again periodically while draws read the view, and the textures of a view are made current, and noted as used by the
// submission, before the first draw of each submission that reads it (and again when an image changed since). A record
// that holds an integer texture gets an integer view, and the feedback buffer tells the shader the element's numeric
// class. The port of VulkanVideoPresenter.BindlessHeap.cs.
//
// Both buffers are shared storage written by the CPU while command buffers may read them, as Vulkan's update-after-bind
// set is: a command in flight that reads an element being resolved reads the old (null) or the new handle. The textures
// no pass writes go into the bindless residency set; those a pass may write are declared to every encoder of a draw that
// reads the heap, as the bindless image tables' are (MetalRenderHost.BindlessImages.cs).
internal sealed partial class MetalRenderHost
{
    // SHARPEMU_METAL_BINDLESS_HEAP=0 leaves the heap off: programs are planned as before (bindless image tables, the
    // 256-candidate indirect limit, off-class candidates read null).
    internal static readonly bool BindlessHeapEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_BINDLESS_HEAP") != "0";

    public bool SupportsBindlessHeap => BindlessHeapEnabled && !BindlessHeapOffForTest;

    // Tests: programs this host plans read through bindless image tables instead of heap records, as with
    // SHARPEMU_METAL_BINDLESS_HEAP=0. Set before the first program is planned.
    internal bool BindlessHeapOffForTest { get; set; }

    // Records are read again after this many submissions, so a rewritten record gets its new texture.
    private const ulong HeapRevalidationSerials = 16;

    // SHARPEMU_METAL_V2_HEAP_EPOCH=0 compares a view only every HeapRevalidationSerials submissions. Otherwise a view is
    // compared again at the next draw that names it whenever guest memory may have changed under it since its last
    // compare: a guest submission began (CPU stores before it), a guest-label wait or rewind passed (CPU stores it
    // signals), or a command write or transfer landed on the records the views hold. So a record the guest rewrites
    // between two draws resolves for the later draw instead of reading the old texture, or null, for up to 16
    // submissions. Record bytes a shader leaves on the GPU are still not seen.
    internal static readonly bool HeapEpochConfigured =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_EPOCH") != "0";

    // Tests set it.
    internal bool HeapEpochEnabled { get; set; } = HeapEpochConfigured;

    // Worker: advances where guest memory under the heaps may have changed.
    private long _heapMemoryEpoch;

    // The records the held views reach, as one sorted union: a command write overlaps it exactly when it overlaps some
    // view's records. Rebuilt before the next query after a view is added, moved or released.
    private readonly SharpEmu.HLE.GpuMemory.SpanSet _heapSpans = new();
    private bool _heapSpansDirty;

    // Tests: compares of a view because its epoch was old.
    internal long HeapEpochRevalidations { get; private set; }

    internal void NoteHeapMemoryChanged()
    {
        _heapMemoryEpoch++;
        _heapPointerEpoch++;
    }

    // Views whose records hold pointers to their descriptors (BindlessHeapDescriptor.PointeeOffset): the descriptors the
    // held records lead to, and where a write to the table itself, not only to those descriptors, may have moved a pointer.
    private readonly SharpEmu.HLE.GpuMemory.SpanSet _heapPointeeSpans = new();
    private readonly List<(ulong Address, ulong Size)> _heapPointeeRanges = [];
    private bool _heapPointeeSpansDirty;
    private long _heapPointerEpoch;

    // A pointer field the host could not read; no guest pointer has these bits.
    private const ulong UnreadableHeapPointer = ulong.MaxValue;

    // Bytes from the heap base to the end of the last descriptor a view reads. A record's descriptor starts FieldOffset
    // into its stride (HeapView.DescriptorAddress), so the last one can end past Records * Stride.
    internal static ulong HeapRecordSpanBytes(in BindlessHeapDescriptor heap, in HeapView view)
    {
        if (view.Records == 0)
        {
            return 0;
        }

        var lastDescriptorEnd = (ulong)(view.Records - 1) * view.Stride + view.FieldOffset + heap.FieldBytes;
        return Math.Max(lastDescriptorEnd, (ulong)view.Records * Math.Max(heap.Stride, heap.FieldBytes));
    }

    // Worker: a command write or transfer of the stream landed on these bytes.
    private void NoteHeapStreamWrite(ulong address, ulong size)
    {
        if (!HeapEpochEnabled || _heapRegionEntries.Count == 0)
        {
            return;
        }

        if (_heapSpansDirty)
        {
            _heapSpansDirty = false;
            _heapSpans.Clear();
            foreach (var region in _heapRegionEntries.Keys.Concat(_heapRecordScans.Keys))
            {
                var heap = region.Heap;
                var bytes = HeapRecordSpanBytes(heap, region.View);
                if (heap.Base != 0 && bytes != 0 && bytes <= ulong.MaxValue - heap.Base)
                {
                    _heapSpans.Add(heap.Base, bytes);
                }
            }
        }

        size = Math.Min(size, ulong.MaxValue - address);
        if (size == 0)
        {
            return;
        }

        if (!_heapSpans.IsEmpty && _heapSpans.Overlaps(address, size))
        {
            NoteHeapMemoryChanged();
            return;
        }

        if (_heapPointeeSpansDirty)
        {
            RebuildHeapPointeeSpans();
        }

        // The pointers are as they were: only the descriptors behind them are compared again.
        if (!_heapPointeeSpans.IsEmpty && _heapPointeeSpans.Overlaps(address, size))
        {
            _heapMemoryEpoch++;
        }
    }

    private void RebuildHeapPointeeSpans()
    {
        _heapPointeeSpansDirty = false;
        _heapPointeeSpans.Clear();
        var ranges = _heapPointeeRanges;
        ranges.Clear();
        foreach (var (region, scan) in _heapRecordScans)
        {
            foreach (var address in scan.Pointees)
            {
                if (address is not (0 or UnreadableHeapPointer))
                {
                    ranges.Add((address, region.Heap.DescriptorBytes));
                }
            }
        }

        // The scan covers image views; a sampler view, or any view with the scan off, watches the records it holds.
        foreach (var (region, entries) in _heapRegionEntries)
        {
            if (region.Heap.PointeeOffset is null)
            {
                continue;
            }

            foreach (var entry in entries.Order)
            {
                if (entry.Pointee is not (0 or UnreadableHeapPointer))
                {
                    ranges.Add((entry.Pointee, region.Heap.DescriptorBytes));
                }
            }
        }

        // In address order, so a fragmented table does not shift the span set for every descriptor.
        ranges.Sort(static (left, right) => left.Address.CompareTo(right.Address));
        foreach (var (address, size) in ranges)
        {
            if (!_heapPointeeSpans.Contains(address, size))
            {
                _heapPointeeSpans.Add(address, size);
            }
        }
    }

    // A heavy frame can take hundreds of submissions. Views stay resident across frames so a once-per-frame pass can read
    // them before the next completed submission resolves any missing entries.
    private const ulong HeapIdleSerials = 256;
    private const long HeapIdleFrames = 2;

    private static ulong HeapElementTableBytes =>
        (ulong)BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * Gen5MslArgumentLayout.HeapElementBytes;

    private static ulong HeapFeedbackBytes => ((ulong)Gen5MslArgumentLayout.HeapPixelMarkWordBase * sizeof(uint)) +
        Gen5MslArgumentLayout.HeapPixelMarkBytes + Gen5MslArgumentLayout.HeapPixelMarkBlocks;

    // Why a record's resolve found no texture: Permanent while its words stay the same (a T# the builder rejects, or whose
    // range is none); Unmapped until its memory is mapped; Lookup until an image comes or goes. None: resolved, or not
    // looked at.
    private enum HeapFailure : byte { None, Permanent, Unmapped, Lookup }

    // One record the shaders marked: the words it was resolved from and what the element table holds for it.
    private sealed class HeapEntry
    {
        public int Slot;
        public uint Index;
        public BindlessHeapViewTable.Region? Region;
        public uint[] Words = [];
        // Where the record's pointer leads, in a view whose records hold pointers.
        public ulong Pointee;
        public bool Resolved;
        public ImageNumericClass NumericClass;
        public ResourceSlotIdentifier Image;
        public ImageRequest Request;
        public MetalImageCache.TextureMemoStamp? Stamp;
        public nint Texture;
        public ulong ResourceId;
        // A texture some pass may write: declared to the encoders instead of made resident.
        public bool Declared;
        // A DCC surface's lookup materializes a clear the GPU may have left since: looked up on every pass.
        public bool LookupEachPass;
        // Made by the record scan (MetalRenderHost.HeapScan.cs) before any shader marked the record (IsScanOnly).
        public bool Written;
        // Why the last resolve found no texture, and what would let a retry find one (RetryFailedHeapEntry).
        public HeapFailure Failure;
        public long FailureImageSet;
        public long FailureFrame;
        // What _heapTextures counts this entry as (CountHeapEntry): the texture and whether it was declared.
        public nint CountedTexture;
        public bool CountedDeclared;
        // Waiting in _heapChangedEntries to be counted again.
        public bool CountQueued;
        // The array of the view the entry is in, its place in that list, and what the array's index holds it under
        // (IndexHeapEntry): the images its stamp depends on, or the list of entries looked at on every pass.
        public HeapArrayEntries? Owner;
        public int OwnerPosition;
        // The texture whose handle the element shows (PublishHeapImage).
        public nint ShownTexture;
        // The period of heap reads it was made in (NoteHeapReads).
        public int MadeInPeriod;
        // Why the last acquire took no stamp (MetalImageCache.LastStampRefusal; report counts only).
        public MetalImageCache.MemoRefusal StampRefusal;
        public MetalImageCache.TextureMemoStamp? IndexedStamp;
        public bool IndexedEachPass;
        // The bytes under its texture as the overlap check knows them, those its record names past them, and those under the
        // texture its element still shows while the new handle waits (MetalRenderHost.HeapOverlap.cs).
        public int Span;
        public int RecordSpan;
        public GuestSpan RecordBytes;
        public GuestSpan SpanBytes;
        public bool SpanInPlace;
        public int ShownSpan;
        public GuestSpan ShownSpanBytes;
        public bool ShownSpanInPlace;
        // The last listing it is in (CollectChangedHeapEntries): one over several changes is listed once.
        public long Listing;
    }

    // The entries of each view in record order, and when they were last compared with the guest's records and made
    // current.
    private sealed class HeapRegionEntries
    {
        public readonly List<HeapEntry> Order = [];
        public ulong ValidatedSerial;
        public long ValidatedEpoch = -1;
        // The heap bytes the span union holds for the view.
        public ulong SpanBase;
        public uint SpanRecords;
        // The entries again, by the array a shader reads them through: a stage makes only those of the arrays it reads
        // current.
        public readonly HeapArrayEntries?[] Arrays = new HeapArrayEntries?[BindlessHeap.ImageKinds.Length];
    }

    // The entries one image array holds of a view, and when their textures were last made current (MakeHeapRegionCurrent).
    private sealed class HeapArrayEntries
    {
        public readonly List<HeapEntry> Entries = [];
        public ulong CurrentSerial = ulong.MaxValue;
        public long CurrentBinding = -1;
        public long CurrentImageSet = -1;
        public long CurrentStencilOwners = -1;
        public long CurrentFrame = -1;
        // The image changes the last pass had seen (MetalImageEpochs.Changes).
        public long CurrentChanges = -1;
        // The entries whose stamp depends on an image, and those a change of an image is not enough to judge by.
        public readonly Dictionary<MetalCachedImage, List<HeapEntry>> ByImage = new();
        // The images the entries' own textures are of, with how many entries each has.
        public readonly Dictionary<MetalCachedImage, int> Named = new();
        // Where the uses of the images above are noted, for all of them at once.
        public readonly MetalImageSharedUse Uses = new();
        public readonly HashSet<HeapEntry> EachPass = [];
        // The entries without a texture that may get one while their record stays as it is (NoteHeapEntryResolution).
        public readonly HashSet<HeapEntry> Unresolved = [];
        // By position in Entries, the bytes an image that came or went has to overlap to move the page versions of the
        // entry's stamp (StampReach); empty for an entry without one. Kept beside each other: a pass after such a change
        // reads these of every entry, and no entry.
        public readonly List<(ulong Start, ulong End)> StampRanges = [];
    }

    /// <summary>Tests: how many images the held views name, and the oldest of their last submissions.</summary>
    internal (int Images, ulong OldestUse) HeapUsesForTest
    {
        get
        {
            var images = _heapRegionEntries.Values.SelectMany(static entries => entries.Arrays).OfType<HeapArrayEntries>()
                .SelectMany(static array => array.Named.Keys).Distinct().ToArray();
            return (images.Length, images.Length == 0 ? 0 : images.Min(static image => image.LastUseSerial));
        }
    }

    private nint _heapElements;
    private nint _heapElementsContents;
    private ulong _heapElementsAddress;
    private nint _heapFeedback;
    private nint _heapFeedbackContents;
    private ulong _heapFeedbackAddress;
    private ulong _heapNullSamplerId;
    private uint[] _heapMarked = [];
    private uint[] _heapClasses = [];
    private readonly Dictionary<(int Slot, uint Index), HeapEntry> _heapEntries = new();
    // The image arrays share their elements (a record has one element in each), and so do the two sampler arrays.
    private readonly BindlessHeapViewTable _heapImageViews = new(BindlessHeap.CallRecordFirstIndex);
    private readonly BindlessHeapViewTable _heapSamplerViews = new(BindlessHeap.CallRecordFirstIndex);
    private readonly Dictionary<BindlessHeapViewTable.Region, HeapRegionEntries> _heapRegionEntries =
        new(ReferenceEqualityComparer.Instance);
    private Action<BindlessHeapViewTable.Region>? _heapRegionReleased;
    private ulong _heapPolledSerial = ulong.MaxValue;
    private ulong _heapRevalidatedSerial;
    private bool _heapPrepared;
    private readonly List<HeapEntry> _heapStaleEntries = [];

    // The heap's textures as one bindless device table: Textures names every one for the residency prune, Declared
    // those declared to the encoders.
    private readonly BindlessDeviceTable _heapTextures = new();
    private bool _heapTexturesChanged;
    // The heap's textures counted incrementally (BindBindlessHeap): every entry whose texture or classification
    // changed since the last bind is queued here and counted again, instead of every entry being walked on each bind
    // that follows a change (one title: tens of thousands of entries, a fifth of the GPU worker in the walk).
    private readonly List<HeapEntry> _heapChangedEntries = [];
    // Entries naming each texture: declared ones, and resident-only ones.
    // SHARPEMU_METAL_V2_HEAP_INCREMENTAL=0 counts every entry again after each change (the earlier full rebuild), for A/B.
    private static readonly bool HeapIncremental =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_INCREMENTAL") != "0";
    private readonly Dictionary<nint, int> _heapDeclaredRefs = new();
    private readonly Dictionary<nint, int> _heapResidentRefs = new();
    private bool _heapDeclaredSetChanged;
    private bool _heapTextureSetChanged;
    private int _heapReports;

    internal long HeapResolvedEntries, HeapReleasedRegions;

    // Report counters (worker; upstream's TakeHeapReport, 3b5896ee4): records marked, resolved to a texture, and why the
    // others read null (texels unmapped, T# rejected, no valid range, no view of the slot's class, a format the slot
    // cannot hold). Unresolved records are looked at again on each revalidation. Read by the [PERF] line (TakeHeapReport).
    internal long HeapMarked, HeapResolved, HeapUnbacked, HeapRejected, HeapInvalid, HeapViewMismatch, HeapUnsupported;

    private bool HeapCreated => _heapElements != 0;

    // The element table, its null elements and the feedback bitsets, made at the first draw that reads the heap.
    private unsafe void EnsureBindlessHeap()
    {
        if (HeapCreated)
        {
            return;
        }

        const nuint options = Mtl.ResourceStorageModeShared | Mtl.ResourceHazardTrackingModeUntracked;
        var elements = MetalNative.SendNewBuffer(_device, SelBindlessNewBuffer, (nuint)HeapElementTableBytes, options);
        var feedback = MetalNative.SendNewBuffer(_device, SelBindlessNewBuffer, (nuint)HeapFeedbackBytes, options);
        if (elements == 0 || feedback == 0)
        {
            throw Fatal($"The bindless heap buffers could not be created: elements=0x{HeapElementTableBytes:X} feedback=0x{HeapFeedbackBytes:X}.");
        }

        SetLabel(elements, "SharpEmu bindless heap elements");
        SetLabel(feedback, "SharpEmu bindless heap feedback");
        _heapElements = elements;
        _heapElementsContents = MetalNative.Send(elements, SelBindlessContents);
        _heapElementsAddress = MetalNative.SendGpuAddress(elements, SelGpuAddress);
        _heapFeedback = feedback;
        _heapFeedbackContents = MetalNative.Send(feedback, SelBindlessContents);
        _heapFeedbackAddress = MetalNative.SendGpuAddress(feedback, SelGpuAddress);
        new Span<byte>((void*)_heapElementsContents, checked((int)HeapElementTableBytes)).Clear();
        new Span<byte>((void*)_heapFeedbackContents, checked((int)HeapFeedbackBytes)).Clear();
        _heapMarked = new uint[BindlessHeap.MarkWords];
        _heapShaderMarks = new uint[BindlessHeap.MarkWords];
        _heapClasses = new uint[BindlessHeap.ClassWords];
        _heapRegionReleased = ReleaseHeapRegion;

        // Every sampler element is the null sampler (an all-zero S#) until its record is read.
        Span<uint> nullSampler = stackalloc uint[4];
        _ = GetSampler(new SamplerDescriptorWords(nullSampler), integerView: false, out _heapNullSamplerId);
        for (var slot = BindlessHeap.SamplerSlot; slot < BindlessHeap.ArrayCount; slot++)
        {
            ElementSpan(slot).Fill(_heapNullSamplerId);
        }

        Console.Error.WriteLine(
            $"[METAL-V2][INFO] Bindless heap: image_arrays={BindlessHeap.ImageKinds.Length} sampler_arrays=2 " +
            $"capacity={BindlessHeap.Capacity} elements=0x{HeapElementTableBytes:X}");
    }

    private unsafe Span<ulong> ElementSpan(int slot) =>
        new((void*)(_heapElementsContents + (nint)((ulong)slot * Gen5MslArgumentLayout.HeapElementsPerArray * sizeof(ulong))),
            (int)Gen5MslArgumentLayout.HeapElementsPerArray);

    private unsafe Span<uint> FeedbackWords =>
        new((void*)_heapFeedbackContents, (int)BindlessHeap.FeedbackWords);

    // The marks of the pixel programs (Gen5MslArgumentLayout.HeapPixelMarkWordBase), a byte for each bit of a mark word.
    private const int WordsPerPixelMarkBlock = 1 << (Gen5MslArgumentLayout.HeapPixelMarkBlockShift - 5);

    private unsafe Span<byte> PixelMarkBytes(int word) => new(
        (byte*)_heapFeedbackContents + ((nint)Gen5MslArgumentLayout.HeapPixelMarkWordBase * sizeof(uint)) + ((nint)word * 32), 32);

    private unsafe Span<byte> PixelMarkBlocks => new(
        (byte*)_heapFeedbackContents + ((nint)Gen5MslArgumentLayout.HeapPixelMarkWordBase * sizeof(uint)) +
        (nint)Gen5MslArgumentLayout.HeapPixelMarkBytes, (int)Gen5MslArgumentLayout.HeapPixelMarkBlocks);

    // The bits of one mark word that pixel programs set.
    private uint PixelMarks(int word)
    {
        if (Volatile.Read(ref PixelMarkBlocks[word / WordsPerPixelMarkBlock]) == 0)
        {
            return 0;
        }

        var bytes = PixelMarkBytes(word);
        var none = Vector128.Equals(Vector128.Create<byte>(bytes[..16]), Vector128<byte>.Zero).ExtractMostSignificantBits() |
            (Vector128.Equals(Vector128.Create<byte>(bytes[16..]), Vector128<byte>.Zero).ExtractMostSignificantBits() << 16);
        return ~none;
    }

    // Shutdown only, once every submission has drained; the image cache owns the textures.
    private void DisposeBindlessHeap()
    {
        _heapEntries.Clear();
        _callRecordEntries.Clear();
        _callRecordImages.Clear();
        _callRecordTextures.Order.Clear();
        Array.Clear(_callRecordTextures.Arrays);
        _heapRegionEntries.Clear();
        _heapRecordScans.Clear();
        _heapImageViews.ReleaseIdle(ulong.MaxValue, ulong.MaxValue, static _ => { });
        _heapSamplerViews.ReleaseIdle(ulong.MaxValue, ulong.MaxValue, static _ => { });
        if (_heapElements != 0)
        {
            MetalNative.SendVoid(_heapElements, SelRelease);
            MetalNative.SendVoid(_heapFeedback, SelRelease);
        }

        foreach (var texture in _heapDeclaredRefs.Keys)
        {
            MetalNative.SendVoid(texture, SelRelease);
        }

        _heapDeclaredRefs.Clear();
        while (_heapLetGo.TryDequeue(out var last))
        {
            MetalNative.SendVoid(last.Texture, SelRelease);
        }

        _heapElements = _heapFeedback = 0;
        _heapElementsContents = _heapFeedbackContents = 0;
    }

    // Once per preparation, before the images of the first stage that reads the heap are found: the records marked by
    // submissions completed since the last look, and the views idle long enough to give up.
    private void PrepareBindlessHeap()
    {
        if (_heapPrepared)
        {
            return;
        }

        _heapPrepared = true;
        EnsureBindlessHeap();
        ReleaseLetGoHeapTextures();
        var completed = CompletedSerial;
        if (completed != _heapPolledSerial)
        {
            _heapPolledSerial = completed;
            ResolveMarkedRecords();
            NoteHeapReads();
            PublishReadyHeapImages();
            ResolveRequestedRecords();
        }

        var serial = SubmissionSerial;
        if (serial - _heapRevalidatedSerial >= HeapRevalidationSerials)
        {
            ReleaseIdleHeapViews(serial);
        }
    }

    // The runs of elements of a stage's heap views, as the stage's shader data (HeapView, two dwords each), each view's
    // records compared with the guest's when due, and its textures current for this submission.
    private void WriteHeapViews(ReadOnlySpan<BindlessHeapDescriptor> heaps, uint[]? arrays, uint[]? samplerArrays, Span<uint> words)
    {
        var serial = SubmissionSerial;
        var completed = HeapCompletedSerialForTest ?? CompletedSerial;
        var frame = Interlocked.Read(ref _flips);
        for (var index = 0; index < heaps.Length; index++)
        {
            ref readonly var heap = ref heaps[index];
            var table = heap.Sampler ? _heapSamplerViews : _heapImageViews;
            var region = table.Acquire(heap, serial, completed, _heapRegionReleased!, out var moved, out var grownFrom, frame);
            if (region is not null && grownFrom is not null)
            {
                CopyHeapEntries(grownFrom, region);
                // The records keep their words: the grown view compares them, and its new records count as written.
                if (_heapRecordScans.Remove(grownFrom, out var grownScan))
                {
                    // Its copy stands for the old run's entries, not for these.
                    grownScan.EntriesSynced = false;
                    _heapRecordScans[region] = grownScan;
                }
            }

            // The GPU reads the element table when a command runs, so an element a command not yet completed reads must not
            // change under it. A small view the guest rewrote while such commands still read its run gets another run for
            // this one (Fork); the old run keeps its textures for them.
            var compared = false;
            if (HeapEagerEnabled && region is { ReadByPending: true } && !moved && region.View.Records <= EagerHeapRecords &&
                _heapRegionEntries.TryGetValue(region, out var pending) && HeapCompareDue(pending, serial))
            {
                if (!HeapRegionChanged(pending))
                {
                    compared = true;
                }
                else if (table.Fork(region, serial, completed, _heapRegionReleased!, out _, frame) is { } fork)
                {
                    // A new run is resolved whole below; one taken over from an idle view is compared as moved.
                    HeapForks++;
                    region = fork;
                    moved = true;
                }
            }

            // A run can hold more pointer records than this access's V# can read.
            var view = region?.View.ForAccess(heap) ?? HeapView.None;
            words[index * (int)HeapView.DwordCount] = view.Word0;
            words[index * (int)HeapView.DwordCount + 1] = view.Word1;
            if (region is null)
            {
                if (heap.Base != 0 && heap.Records != 0 && _heapReports++ < 16)
                {
                    Console.Error.WriteLine(
                        $"[METAL-V2][WARN] Bindless heap view has no elements left: heap=0x{heap.Base:X16} records={heap.Records} " +
                        $"stride={heap.Stride}; its records read as null.");
                }

                continue;
            }

            // A small access needs its descriptors before its first read, even when a longer V# shares the run: the records it
            // can name are resolved, and the shared tail is left to its own users. The arrays are the ones the program itself
            // reads the view through, so a view of a shape no shader has read yet waits for no marks either: a dispatch the
            // guest runs once, to bake a texture, would keep the nulls it read for good.
            if (HeapEagerEnabled && view.Records is > 0 and <= EagerHeapRecords)
            {
                region.Slots |= NamedHeapArrays(heap.Sampler ? samplerArrays : arrays, index);
                ResolveEagerHeapRecords(region, view.Records);
            }

            var scanned = !heap.Sampler && HeapScanEnabled;
            if (!_heapRegionEntries.TryGetValue(region, out var entries))
            {
                // A view no shader has marked yet: records the guest wrote since the scan's baseline resolve now.
                if (scanned)
                {
                    ScanWrittenRecords(region, frame);
                    if (_heapRegionEntries.TryGetValue(region, out entries))
                    {
                        MakeHeapRegionCurrent(entries, serial, HeapArraysOf(arrays, index));
                    }
                }

                continue;
            }

            // Only a view some draw reads is compared with the guest's records: an idle view's memory may hold anything,
            // and is read again when a draw comes back to it. A run that moved to this heap is compared now: the records
            // that are the same textures at the new address keep their elements.
            if (entries.SpanBase != region.Heap.Base || entries.SpanRecords != region.View.Records)
            {
                entries.SpanBase = region.Heap.Base;
                entries.SpanRecords = region.View.Records;
                _heapSpansDirty = true;
            }

            var stale = HeapEpochEnabled && entries.ValidatedEpoch != _heapMemoryEpoch;
            var due = moved || HeapCompareDue(entries, serial);
            if (scanned && !moved && !compared && TryCompareHeapRecordsOnce(region, entries, serial, frame, due))
            {
                HeapEpochRevalidations += stale ? 1 : 0;
                MakeHeapRegionCurrent(entries, serial, HeapArraysOf(arrays, index));
                continue;
            }

            if (due)
            {
                if (stale && !moved)
                {
                    HeapEpochRevalidations++;
                }

                if (compared)
                {
                    // Compared above, and no record changed: only the ones without a texture are looked at again.
                    entries.ValidatedSerial = serial;
                    entries.ValidatedEpoch = _heapMemoryEpoch;
                    RetryUnresolvedHeapEntries(entries);
                }
                else
                {
                    if (scanned && _heapRecordScans.TryGetValue(region, out var scan))
                    {
                        // The entries take what they read now, whatever the scan reads after them.
                        scan.EntriesSynced = false;
                    }

                    HeapComparesTwice += scanned ? 1 : 0;
                    RevalidateHeapRegion(entries, serial);
                }
            }

            if (scanned)
            {
                ScanWrittenRecords(region, frame);
                if (!moved)
                {
                    // One that has just moved may do so again with its next draw.
                    SyncHeapEntries(region, entries);
                }
            }

            if (!heap.Sampler)
            {
                MakeHeapRegionCurrent(entries, serial, HeapArraysOf(arrays, index));
            }
        }
    }

    // Views of at most this many records are resolved before their first read; a larger one, a title's texture heap of tens
    // of thousands of records, resolves only the records the shaders mark and the ones the guest writes.
    internal const uint EagerHeapRecords = 1024;

    // SHARPEMU_METAL_V2_HEAP_EAGER=0: a small view's records wait for a shader's mark or a guest write, and a record the
    // guest rewrites changes its element in place, also while commands not yet completed read it.
    internal static readonly bool HeapEagerConfigured =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_EAGER") != "0";

    // Tests set them: the eager records, and the last submission the views count as completed.
    internal bool HeapEagerEnabled { get; set; } = HeapEagerConfigured;

    internal ulong? HeapCompletedSerialForTest { get; set; }

    internal BindlessHeapViewTable HeapImageViews => _heapImageViews;

    internal ulong HeapElementForTest(int slot, uint index) => ElementSpan(slot)[(int)index];

    /// <summary>Tests: how many other images each held entry at this element was stamped beside, by array; none for one
    /// without a stamp.</summary>
    internal int[] HeapStampOthersForTest(uint index) => Enumerable.Range(0, BindlessHeap.ImageKinds.Length)
        .Where(slot => _heapEntries.TryGetValue((slot, index), out var entry) && entry.Stamp is not null)
        .Select(slot => _heapEntries[(slot, index)].Stamp?.Others?.Length ?? 0).ToArray();

    // Report counters (worker): elements made before a shader read them, and views given another run because commands not
    // yet completed read the one they had.
    internal long HeapEagerEntries, HeapForks;

    // Whether the view's records are to be compared with the guest's: its memory may have changed, or they were not
    // compared for a while.
    private bool HeapCompareDue(HeapRegionEntries entries, ulong serial) =>
        (HeapEpochEnabled && entries.ValidatedEpoch != _heapMemoryEpoch) || serial - entries.ValidatedSerial >= HeapRevalidationSerials;

    // Gives the records an access can name an entry in each array its program reads the view through, the shaders have read
    // the run through, or one of its shape before it (BindlessHeapViewTable.Region.Slots). A shape no shader has read yet
    // waits for its first marks only when its program does not name the arrays. No shader has asked for these records either, so an image one is held to the record scan's rules
    // (IsScanOnly): it takes only a T# the cache can make an image of, leaves the images the GPU writes as they are, and is
    // dropped when it resolves to nothing, until a shader marks it.
    private void ResolveEagerHeapRecords(BindlessHeapViewTable.Region region, uint records)
    {
        var slots = region.Slots;
        var newSlots = (slots & ~region.ResolvedSlots) != 0;
        if (slots == 0 || (!newSlots && records <= region.ResolvedRecords))
        {
            return;
        }

        for (var remaining = slots; remaining != 0; remaining &= remaining - 1)
        {
            var slot = BitOperations.TrailingZeroCount(remaining);
            for (var record = 0u; record < records; record++)
            {
                var index = region.View.First + record;
                if (_heapEntries.ContainsKey((slot, index)))
                {
                    continue;
                }

                _heapMarked[slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(index >> 5)] |= 1u << (int)(index & 31);
                HeapEagerEntries++;
                AddHeapEntry(slot, index, region, written: slot < BindlessHeap.ImageKinds.Length);
            }
        }

        // The resolved records are complete in every resolved array, including any this access added.
        region.ResolvedRecords = newSlots ? records : Math.Max(region.ResolvedRecords, records);
        region.ResolvedSlots = slots;
    }

    // Whether a record of the view's entries no longer holds the words its entry was resolved from.
    private bool HeapRegionChanged(HeapRegionEntries entries)
    {
        if (HeapBulkReadsActive && EntriesRegion(entries) is { Heap.PointeeOffset: null } region)
        {
            return HeapRegionChangedInRuns(entries, region);
        }

        Span<uint> words = stackalloc uint[8];
        foreach (var entry in entries.Order)
        {
            if (!words[..ReadHeapRecord(entry, words)].SequenceEqual(entry.Words))
            {
                return true;
            }
        }

        return false;
    }

    // A T# that had no texture when it was last looked at (its memory was not mapped) is looked at again.
    private void RetryUnresolvedHeapEntries(HeapRegionEntries entries)
    {
        _heapRetryEntries.Clear();
        foreach (var array in entries.Arrays)
        {
            if (array is not { Unresolved.Count: > 0 })
            {
                continue;
            }

            foreach (var entry in array.Unresolved)
            {
                if (!entry.Resolved && RetryFailedHeapEntry(entry))
                {
                    _heapRetryEntries.Add(entry);
                }
            }
        }

        foreach (var entry in _heapRetryEntries)
        {
            if (_heapEntries.TryGetValue((entry.Slot, entry.Index), out var current) && ReferenceEquals(current, entry) &&
                !DropUnreadHeapEntry(entry))
            {
                HeapRecordsRetried++;
                ResolveHeapEntry(entry);
            }
        }
    }

    // Every entry of a view's list holds that view's region while the view keeps it.
    private static BindlessHeapViewTable.Region? EntriesRegion(HeapRegionEntries entries) =>
        entries.Order.Find(static entry => entry.Region is not null)?.Region;

    // A heap that grew past its run takes a larger one: the records its shaders read through the old run get their
    // elements in the new run now, so a draw reads them at once instead of null until the next marks come back.
    private void CopyHeapEntries(BindlessHeapViewTable.Region from, BindlessHeapViewTable.Region to)
    {
        if (!_heapRegionEntries.TryGetValue(from, out var entries))
        {
            return;
        }

        foreach (var entry in entries.Order.ToArray())
        {
            var index = to.View.First + (entry.Index - from.View.First);
            if (!to.Holds(index) || _heapEntries.ContainsKey((entry.Slot, index)))
            {
                continue;
            }

            _heapMarked[entry.Slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(index >> 5)] |= 1u << (int)(index & 31);
            AddHeapEntry(entry.Slot, index, to, entry.Written);
        }
    }

    private HeapEntry AddHeapEntry(int slot, uint index, BindlessHeapViewTable.Region region, bool written = false)
    {
        HeapMarked++;
        var entry = new HeapEntry { Slot = slot, Index = index, Region = region, Written = written, MadeInPeriod = _heapReadPeriods };
        region.Slots |= 1u << slot;
        if (_heapEntries.TryGetValue((slot, index), out var replaced) && replaced.CountedTexture != 0)
        {
            // The heap no longer names the replaced entry's texture through it.
            DetachHeapEntry(replaced);
        }

        if (replaced is not null)
        {
            DropHeapSpan(replaced);
        }

        _heapEntries[(slot, index)] = entry;
        if (!_heapRegionEntries.TryGetValue(region, out var entries))
        {
            entries = new HeapRegionEntries { ValidatedSerial = SubmissionSerial, ValidatedEpoch = _heapMemoryEpoch };
            _heapRegionEntries.Add(region, entries);
            _heapSpansDirty = true;
        }

        var position = entries.Order.Count;
        while (position > 0 && (entries.Order[position - 1].Index > index ||
                   (entries.Order[position - 1].Index == index && entries.Order[position - 1].Slot > slot)))
        {
            position--;
        }

        entries.Order.Insert(position, entry);
        AddToHeapArray(entries, entry);
        Span<uint> words = stackalloc uint[8];
        entry.Words = words[..ReadHeapRecord(entry, words)].ToArray();
        ResolveHeapEntry(entry);
        NoteHeapEntryRead(region, entry);
        return entry;
    }

    // A view gives its elements up: they read null again, and a later view that takes them starts unmarked.
    private void ReleaseHeapRegion(BindlessHeapViewTable.Region region)
    {
        HeapReleasedRegions++;
        var sampler = region.Heap.Sampler;
        if (_heapRecordScans.Remove(region))
        {
            _heapSpansDirty = true;
        }

        _heapPointeeSpansDirty |= region.Heap.PointeeOffset is not null;
        if (_heapRegionEntries.Remove(region, out var entries))
        {
            _heapSpansDirty = true;
            foreach (var entry in entries.Order)
            {
                _heapEntries.Remove((entry.Slot, entry.Index));
                _heapMarked[entry.Slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(entry.Index >> 5)] &= ~(1u << (int)(entry.Index & 31));
                DetachHeapEntry(entry);
                if (sampler)
                {
                    ElementSpan(entry.Slot)[(int)entry.Index] = _heapNullSamplerId;
                }
                else
                {
                    ForgetPendingHeapPublish((entry.Slot, entry.Index));
                    WriteHeapImage(entry.Slot, entry.Index, 0);
                }
            }
        }

        // The marks of the words the run touches: a neighbour's shader marks its element again when it reads it.
        var firstSlot = sampler ? BindlessHeap.SamplerSlot : 0;
        var endSlot = sampler ? BindlessHeap.ArrayCount : BindlessHeap.ImageKinds.Length;
        var firstWord = (int)(region.View.First >> 5);
        var endWord = (int)((region.View.First + region.Length + 31) >> 5);
        var feedback = FeedbackWords;
        for (var slot = firstSlot; slot < endSlot; slot++)
        {
            var start = slot * (int)BindlessHeap.FeedbackWordsPerArray;
            for (var word = start + firstWord; word < start + endWord; word++)
            {
                Volatile.Write(ref feedback[word], 0);
                PixelMarkBytes(word).Clear();
                _heapShaderMarks[word] = 0;
            }
        }

        ClearHeapRequest(region);
    }

    // The marks of the submissions completed since the last look: each fresh mark of an element a view holds becomes an
    // entry, its record read and resolved.
    private void ResolveMarkedRecords()
    {
        const int blockWords = 64;
        var marked = FeedbackWords[..(int)BindlessHeap.MarkWords];
        for (var word = 0; word < marked.Length; word++)
        {
            // Most of these tens of thousands of words hold no mark, and a block of them is told by one compare: a word
            // without one adds nothing below. A mark set meanwhile stays set and is found the next time, as one set behind
            // this loop is.
            if (word % blockWords == 0)
            {
                while (word + blockWords <= marked.Length && !marked.Slice(word, blockWords).ContainsAnyExcept(0u) &&
                    !PixelMarkBlocks.Slice(word / WordsPerPixelMarkBlock, blockWords / WordsPerPixelMarkBlock).ContainsAnyExcept((byte)0))
                {
                    word += blockWords;
                }

                if (word >= marked.Length)
                {
                    break;
                }
            }

            var live = Volatile.Read(ref marked[word]) | PixelMarks(word);
            _heapShaderMarks[word] |= live;
            var fresh = live & ~_heapMarked[word];
            if (fresh == 0)
            {
                continue;
            }

            _heapMarked[word] |= fresh;
            var slot = word / (int)BindlessHeap.FeedbackWordsPerArray;
            var first = (uint)(word % (int)BindlessHeap.FeedbackWordsPerArray) * 32;
            while (fresh != 0)
            {
                var index = first + (uint)BitOperations.TrailingZeroCount(fresh);
                fresh &= fresh - 1;
                if (index >= BindlessHeap.CallRecordFirstIndex)
                {
                    // Call records own these elements; the shader reads a heap record past the heap's range as null.
                    continue;
                }

                // An element no view holds was marked before its view gave it up.
                var sampler = slot >= BindlessHeap.ImageKinds.Length;
                if ((sampler ? _heapSamplerViews : _heapImageViews).Find(index) is not { } region)
                {
                    _heapMarked[word] &= ~(1u << (int)(index & 31));
                    continue;
                }

                AddHeapEntry(slot, index, region);
            }
        }
    }

    private void ReleaseIdleHeapViews(ulong serial)
    {
        _heapRevalidatedSerial = serial;
        var frame = Interlocked.Read(ref _flips);
        if (serial > HeapIdleSerials && frame > HeapIdleFrames)
        {
            var completed = CompletedSerial;
            _heapImageViews.ReleaseIdle(serial - HeapIdleSerials, completed, _heapRegionReleased!, frame - HeapIdleFrames);
            _heapSamplerViews.ReleaseIdle(serial - HeapIdleSerials, completed, _heapRegionReleased!, frame - HeapIdleFrames);
        }
    }

    // The entries of one view, in record order, compared with their records now: a changed record is resolved again.
    private void RevalidateHeapRegion(HeapRegionEntries entries, ulong serial)
    {
        if (HeapBulkReadsActive && EntriesRegion(entries) is not { Heap.PointeeOffset: not null })
        {
            // Records read in runs (MetalRenderHost.HeapRuns.cs, SHARPEMU_HEAP_BULK_READS). The records of a pointer view
            // hold where each descriptor is, so each is read on its own.
            RevalidateHeapRegionInRuns(entries, serial);
            return;
        }

        entries.ValidatedSerial = serial;
        entries.ValidatedEpoch = _heapMemoryEpoch;
        Span<uint> words = stackalloc uint[8];
        foreach (var entry in entries.Order.ToArray())
        {
            if (entry.Region is null || !_heapEntries.TryGetValue((entry.Slot, entry.Index), out var current) ||
                !ReferenceEquals(current, entry))
            {
                // Released by a resolve of an earlier entry (the view lost its run).
                continue;
            }

            var read = words[..ReadHeapRecord(entry, words)];
            // A T# that had no texture when it was last looked at is looked at again once that can change.
            if (read.SequenceEqual(entry.Words) &&
                (entry.Resolved || entry.Slot >= BindlessHeap.ImageKinds.Length ||
                 HeapRecordClass(entry, read) == ImageNumericClass.Unsupported || !RetryFailedHeapEntry(entry)))
            {
                continue;
            }

            if (DropUnreadHeapEntry(entry))
            {
                continue;
            }

            entry.Words = read.ToArray();
            ResolveHeapEntry(entry);
        }
    }

    // Each texture of a view as an acquire now would give it, and noted as used by this submission (an image the cache
    // drops is retired after the last submission that noted it): once per submission, and again when an image changed
    // since the last pass.
    // Only the arrays the stage reads (a bit per array): a texture another array holds is made current for the stage that
    // reads that one. One title's skinning program (400 dispatches a frame) reads 2D textures of its heap and
    // writes through a buffer that covers a layered shadow map, which every dispatch then loaded from guest memory again.
    private void MakeHeapRegionCurrent(HeapRegionEntries entries, ulong serial, uint arrays)
    {
        for (var slot = 0; slot < entries.Arrays.Length; slot++)
        {
            if ((arrays & (1u << slot)) != 0 && entries.Arrays[slot] is { Entries.Count: > 0 } array)
            {
                MakeHeapArrayCurrent(array, serial);
            }
        }
    }

    // SHARPEMU_METAL_V2_HEAP_ARRAYS=0 makes every array of a view current for a stage that reads any of them, as before.
    private static readonly bool HeapArraysApart =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_ARRAYS") != "0";

    // The arrays a stage reads a view through, one bit each; all of them when its program does not say.
    private static uint HeapArraysOf(uint[]? arrays, int view) =>
        HeapArraysApart && arrays is not null && view < arrays.Length ? arrays[view] : uint.MaxValue;

    // The arrays a stage's program names for a view, and none when it does not say: an entry is made in each of them.
    private static uint NamedHeapArrays(uint[]? arrays, int view) =>
        arrays is not null && view < arrays.Length && arrays[view] != uint.MaxValue ? arrays[view] : 0;

    private static void AddToHeapArray(HeapRegionEntries entries, HeapEntry entry)
    {
        if (entry.Slot >= entries.Arrays.Length)
        {
            return;
        }

        var array = entries.Arrays[entry.Slot] ??= new HeapArrayEntries();
        entry.Owner = array;
        entry.OwnerPosition = array.Entries.Count;
        array.Entries.Add(entry);
        array.StampRanges.Add(default);
    }

    private void RemoveFromHeapArray(HeapEntry entry)
    {
        if (entry.Owner is not { } array)
        {
            return;
        }

        UnindexHeapEntry(entry);
        array.Unresolved.Remove(entry);
        var last = array.Entries[^1];
        array.Entries[entry.OwnerPosition] = last;
        last.OwnerPosition = entry.OwnerPosition;
        array.StampRanges[entry.OwnerPosition] = array.StampRanges[^1];
        array.Entries.RemoveAt(array.Entries.Count - 1);
        array.StampRanges.RemoveAt(array.StampRanges.Count - 1);
        entry.Owner = null;
    }

    private void MakeHeapArrayCurrent(HeapArrayEntries entries, ulong serial)
    {
        if (_imageCache.HasDeferredRefreshes && _imageCache.DefersRefreshOfAny(entries.ByImage))
        {
            // An attachment that waits for its pass is one of these textures, or lies over one: it is uploaded now. Another
            // one changes nothing here, and looking every texture up again for it was most of the heap's upkeep.
            _imageCache.DrainDeferredRefreshes();
        }

        var binding = _imageCache.Epochs.Binding;
        var imageSet = _imageCache.ImageSetVersion;
        if (entries.CurrentSerial == serial && entries.CurrentBinding == binding && entries.CurrentImageSet == imageSet)
        {
            return;
        }

        var begun = System.Diagnostics.Stopwatch.GetTimestamp();
        HeapPassStartsForTest?.Invoke();
        long changes, stencilOwners;
        var frame = Interlocked.Read(ref _flips);
        _heapStaleEntries.Clear();
        List<HeapEntry> visited;
        using (_imageCache.HoldForReacquire())
        {
            // Read with the cache lock held, under which images change: a guest thread's store that marks its images stale
            // as this pass begins is either in these counts or comes after the pass. Read before the lock, the pass went by
            // counts from before such a store, met the images as they were after it, and left out the entries over them
            // until the next pass (what SHARPEMU_METAL_V2_HEAP_PARTIAL=verify named while a title streamed textures).
            binding = _imageCache.Epochs.Binding;
            imageSet = _imageCache.ImageSetVersion;
            changes = _imageCache.Epochs.Changes;
            stencilOwners = _imageCache.StencilOwnersVersion;
            // Within a frame only the entries whose images changed since the last pass can have gone stale, and those an
            // image came or went over (which is when the owners of a stamp's pages move), while no stencil plane did: a pass
            // looks at those alone. The first pass of a frame looks at every entry, which also fits the resident levels.
            HeapPasses++;
            var full = !HeapPartialPasses || entries.CurrentChanges < 0 ? HeapFullPass.First
                : entries.CurrentStencilOwners != stencilOwners ? HeapFullPass.Stencil
                : entries.CurrentFrame != frame ? HeapFullPass.Frame
                : CollectChangedHeapEntries(entries, changes, imageSet);
            var partial = full == HeapFullPass.None;
            HeapFullBy[(int)full]++;
            HeapPartial += partial ? 1 : 0;
            visited = partial ? _heapVisitedEntries : entries.Entries;
            HeapVisited += visited.Count;
            if (partial && entries.CurrentSerial != serial)
            {
                // Every image the view names is in use by this submission; the entries visited note theirs again.
                _imageCache.NoteSharedUseHeld(entries.Uses, entries.Named.Keys);
            }

            foreach (var entry in visited)
            {
                if (!entry.Resolved)
                {
                    continue;
                }

                if (entry.LookupEachPass || entry.Stamp is not { } stamp)
                {
                    HeapStaleBy[0]++;
                    HeapNoStampBy[entry.LookupEachPass ? 0 : (int)entry.StampRefusal]++;
                    _heapStaleEntries.Add(entry);
                    continue;
                }

                if (stamp.StencilOwners != stencilOwners && _imageCache.TryRestampStencilHeld(in stamp, out var restamped))
                {
                    HeapRestamped++;
                    stamp = restamped;
                    entry.Stamp = restamped;
                }

                if (!_imageCache.TryReacquireTextureViewHeld(entry.Image, entry.Request, in stamp, deferredApart: true))
                {
                    HeapStaleBy[(int)_imageCache.LastReacquireRefusal]++;
                    _heapStaleEntries.Add(entry);
                }
            }

            if (partial && HeapPartialVerify != 0 && HeapPasses % HeapPartialVerify == 0)
            {
                VerifyPartialHeapPass(entries, changes);
            }
        }

        HeapStale += _heapStaleEntries.Count;
        var kept = 0;
        for (var index = 0; index < _heapStaleEntries.Count; index++)
        {
            var entry = _heapStaleEntries[index];
            // An element only the record scan made is good while its texture stays as it was found. No shader has asked for
            // it, and its record may name memory the guest gave to other textures since: looked up again and again, such
            // records replaced each other's images (one title: 13,000 of them, 0.5 fps). A shader that reads the
            // record marks it, and it is then kept.
            if (HeapScanOnlyOnce && !IsEagerHeapEntry(entry) && IsScanOnly(entry))
            {
                HeapScanStaleDropped++;
                RemoveWrittenEntry(entry);
                continue;
            }

            // The same for a record the shaders read once and no longer do.
            if (DropUnreadHeapEntry(entry))
            {
                continue;
            }

            _heapStaleEntries[kept++] = entry;
        }

        _heapStaleEntries.RemoveRange(kept, _heapStaleEntries.Count - kept);
        foreach (var entry in _heapStaleEntries)
        {
            ResolveHeapEntry(entry);
        }

        _heapStaleEntries.Clear();
        // What a pass may write moves the binding epoch: the entries are classified again.
        if (entries.CurrentBinding != binding)
        {
            foreach (var entry in visited)
            {
                if (entry.Resolved && entry.Declared != HeapTextureDeclared(entry.Image))
                {
                    entry.Declared = !entry.Declared;
                    NoteHeapEntryChanged(entry);
                }
            }
        }

        entries.CurrentSerial = serial;
        entries.CurrentBinding = binding;
        entries.CurrentImageSet = imageSet;
        entries.CurrentStencilOwners = stencilOwners;
        entries.CurrentFrame = frame;
        entries.CurrentChanges = changes;
        HeapPassTicks += System.Diagnostics.Stopwatch.GetTimestamp() - begun;
    }

    // SHARPEMU_METAL_V2_HEAP_PARTIAL=0 looks at every entry of a view on every pass, as before.
    private static readonly bool HeapPartialPasses =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_PARTIAL") != "0";

    // SHARPEMU_METAL_V2_HEAP_PARTIAL=verify (diagnostic; =sample: one pass in 61): a partial pass also looks at every other entry, and counts and names
    // the ones that went stale without the pass seeing it.
    private static readonly int HeapPartialVerifyConfigured =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_PARTIAL") switch { "verify" => 1, "sample" => 61, _ => 0 };

    // Tests set it.
    internal int HeapPartialVerify { get; set; } = HeapPartialVerifyConfigured;

    // Entries the verify mode found stale that the pass had left out, in the whole run: missed, and late, those one of whose
    // images changed after the pass had read the counts (another entry's texture reshaped by the pass itself): the ring
    // holds the change, and the next pass looks at them, as after a pass that looked at every entry.
    internal long HeapPartialMissed, HeapPartialLate;

    // Tests: runs where a pass has decided to look but not yet taken the cache lock.
    internal Action? HeapPassStartsForTest { get; set; }

    // SHARPEMU_METAL_V2_HEAP_SET_RANGES=0 looks at every entry again whenever an image came or went anywhere, as before.
    private static readonly bool HeapSetRangesConfigured =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_SET_RANGES") != "0";

    // Tests set it.
    internal bool HeapSetRangesEnabled { get; set; } = HeapSetRangesConfigured;

    // Why a pass looked at every entry (None: it did not): the view's first, a stencil plane came or went, a new frame, an
    // image came or went and which one is not known (or SHARPEMU_METAL_V2_HEAP_SET_RANGES=0), more changes than are kept.
    internal enum HeapFullPass : byte { None, First, Stencil, Frame, ImageSet, Changes, Count }

    internal readonly long[] HeapFullBy = new long[(int)HeapFullPass.Count];

    // The partial passes that looked at the entries under an image that came or went, and how many entries those were.
    internal long HeapSetPasses, HeapSetVisited;

    private void VerifyPartialHeapPass(HeapArrayEntries entries, long changes)
    {
        var seen = changes;
        _heapChangedImages.Clear();
        foreach (var entry in entries.Entries)
        {
            if (!entry.Resolved || entry.LookupEachPass || entry.Stamp is not { } stamp ||
                _imageCache.TryReacquireTextureViewHeld(entry.Image, entry.Request, in stamp, deferredApart: true) ||
                _heapStaleEntries.Contains(entry))
            {
                continue;
            }

            var refusal = _imageCache.LastReacquireRefusal;
            if (ChangedSince(in stamp, ref seen))
            {
                HeapPartialLate++;
                continue;
            }

            _heapStaleEntries.Add(entry);
            if (HeapPartialMissed++ < 32)
            {
                Console.Error.WriteLine($"[METAL-V2][HEAP-PARTIAL] missed: refusal={refusal} slot={entry.Slot} " +
                    $"index={entry.Index} data=0x{stamp.Image.Description.Data.Address:X} others={stamp.Others?.Length ?? 0}");
            }
        }

        _heapChangedImages.Clear();

        // Whether an image of the stamp is among those the ring took in after the pass read it.
        bool ChangedSince(in MetalImageCache.TextureMemoStamp stamp, ref long seen)
        {
            var now = _imageCache.Epochs.Changes;
            if (now != seen)
            {
                if (!_imageCache.Epochs.TryGetChangedImages(seen, now, _heapChangedImages))
                {
                    return false;
                }

                seen = now;
            }

            return _heapChangedImages.Count != 0 && (_heapChangedImages.Contains(stamp.Image) ||
                Array.Exists(stamp.Others ?? [], _heapChangedImages.Contains));
        }
    }

    // SHARPEMU_METAL_V2_HEAP_SCAN_KEEP=1 looks a stale element of the record scan up again, as before.
    private static readonly bool HeapScanOnlyOnce =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_SCAN_KEEP") != "1";

    internal long HeapScanStaleDropped, HeapUnreadDropped;

    // The records a compare resolved again because the guest had changed them, and because they had no texture.
    internal long HeapRecordsChanged, HeapRecordsRetried;

    // Which records the shaders read lately. A mark stays set once a shader made it, so the marks are taken and cleared
    // every few frames (HeapReadFrames; SHARPEMU_METAL_V2_HEAP_READ_FRAMES=<n>, 0 keeps every record for good, as before):
    // a record with none in this period and the one before it is read by no shader. Its texture is kept while it holds, but
    // not looked up again when it does not: the record may name memory the guest has reused, and the textures of a scene
    // left behind replaced those of the next one over the same bytes on every pass (one title, between two
    // scenes: 125,000 lookups in two seconds). A shader that reads the record again marks it, and it resolves as a new one,
    // but reads null until the mark is back: long enough a period that a camera that turns back finds its textures.
    private static readonly int HeapReadFrames =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_READ_FRAMES"), out var readFrames) && readFrames >= 0 ? readFrames : 30;

    // The marks of the period before; those of this one are in the feedback buffer.
    private uint[] _heapReadBefore = [];
    private long _heapReadSince = -1;
    private int _heapReadPeriods;

    /// <summary>Tests: every submission ends a period, however few frames it had.</summary>
    internal bool HeapReadPeriodEndsForTest { get; set; }

    private void NoteHeapReads()
    {
        if (HeapReadFrames == 0)
        {
            return;
        }

        var frame = Interlocked.Read(ref _flips);
        if (_heapReadSince < 0)
        {
            _heapReadBefore = new uint[BindlessHeap.MarkWords];
            _heapReadSince = frame;
        }

        if (frame - _heapReadSince < HeapReadFrames && !HeapReadPeriodEndsForTest)
        {
            return;
        }

        // A mark the GPU makes while its word is cleared can be lost; the record's next read makes it again.
        var live = FeedbackWords[..(int)BindlessHeap.MarkWords];
        for (var word = 0; word < live.Length; word++)
        {
            _heapReadBefore[word] = Volatile.Read(ref live[word]);
            if (_heapReadBefore[word] != 0)
            {
                Volatile.Write(ref live[word], 0u);
            }
        }

        var blocks = PixelMarkBlocks;
        for (var block = 0; block < blocks.Length; block++)
        {
            if (Volatile.Read(ref blocks[block]) == 0)
            {
                continue;
            }

            for (var word = block * WordsPerPixelMarkBlock; word < (block + 1) * WordsPerPixelMarkBlock; word++)
            {
                _heapReadBefore[word] |= PixelMarks(word);
            }

            // Its byte first: a shader that finds an element unmarked after this sets both again.
            Volatile.Write(ref blocks[block], 0);
            for (var word = block * WordsPerPixelMarkBlock; word < (block + 1) * WordsPerPixelMarkBlock; word++)
            {
                PixelMarkBytes(word).Clear();
            }
        }

        _heapReadSince = frame;
        _heapReadPeriods++;
    }

    // Gives up an entry about to be looked up again whose record no shader reads any more; true when it did.
    private bool DropUnreadHeapEntry(HeapEntry entry)
    {
        if (!IsUnreadHeapEntry(entry))
        {
            return false;
        }

        HeapUnreadDropped++;
        RemoveWrittenEntry(entry);
        return true;
    }

    // An entry of a small view, whose records all have one before their first read (ResolveEagerHeapRecords): nothing would
    // make it again before a shader reads null through it.
    private static bool IsEagerHeapEntry(HeapEntry entry) =>
        entry.Region is { ResolvedRecords: not 0 } region && (region.ResolvedSlots & (1u << entry.Slot)) != 0 &&
        entry.Index - region.View.First < region.ResolvedRecords;

    private bool IsUnreadHeapEntry(HeapEntry entry)
    {
        // The first period holds marks from before it began.
        if (HeapReadFrames == 0 || _heapReadPeriods < 2 || entry.Region is null || entry.MadeInPeriod >= _heapReadPeriods - 1 ||
            IsEagerHeapEntry(entry))
        {
            return false;
        }

        var word = entry.Slot * (int)BindlessHeap.FeedbackWordsPerArray + (int)(entry.Index >> 5);
        var bit = 1u << (int)(entry.Index & 31);
        return ((_heapReadBefore[word] | Volatile.Read(ref FeedbackWords[word]) | PixelMarks(word)) & bit) == 0;
    }

    // Report counters (worker): the passes over a view's textures, those that looked only at what changed, the entries
    // looked at and the ones resolved again.
    internal long HeapPasses, HeapPartial, HeapVisited, HeapStale, HeapRestamped;

    // The entries a pass resolved again by why (MetalImageCache.MemoRefusal; 0 is a texture looked up on every pass).
    internal readonly long[] HeapStaleBy = new long[(int)MetalImageCache.MemoRefusal.Count];

    // Those looked up on every pass by why they hold no stamp (0: a DCC surface).
    internal readonly long[] HeapNoStampBy = new long[(int)MetalImageCache.MemoRefusal.Count];

    private string FormatHeapPassCounters()
    {
        static string Reasons(long[] counts, string first) => string.Join(',', counts
            .Select(static (count, reason) => (count, reason)).Where(static by => by.count != 0)
            .Select(by => $"{(by.reason == 0 ? first : ((MetalImageCache.MemoRefusal)by.reason).ToString())}:{by.count}"));
        var text = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"entries={_heapEntries.Count} passes={Interlocked.Exchange(ref HeapPasses, 0)} partial={Interlocked.Exchange(ref HeapPartial, 0)} " +
            $"visited={Interlocked.Exchange(ref HeapVisited, 0)} stale={Interlocked.Exchange(ref HeapStale, 0)} missed_total={HeapPartialMissed} late_total={HeapPartialLate} " +
            $"full_by=(first:{HeapFullBy[(int)HeapFullPass.First]},stencil:{HeapFullBy[(int)HeapFullPass.Stencil]}," +
            $"frame:{HeapFullBy[(int)HeapFullPass.Frame]},set:{HeapFullBy[(int)HeapFullPass.ImageSet]}," +
            $"changes:{HeapFullBy[(int)HeapFullPass.Changes]}) " +
            $"set_passes={Interlocked.Exchange(ref HeapSetPasses, 0)} set_visited={Interlocked.Exchange(ref HeapSetVisited, 0)} " +
            $"restamped={Interlocked.Exchange(ref HeapRestamped, 0)} scan_dropped={Interlocked.Exchange(ref HeapScanStaleDropped, 0)} " +
            $"unread_dropped={Interlocked.Exchange(ref HeapUnreadDropped, 0)} changed={Interlocked.Exchange(ref HeapRecordsChanged, 0)} " +
            $"retried={Interlocked.Exchange(ref HeapRecordsRetried, 0)} deferred={Interlocked.Exchange(ref HeapPublishesDeferred, 0)} pending={_heapPendingPublish.Count} " +
            $"pass_us={TakeMicroseconds(ref HeapPassTicks)} declare_us={TakeMicroseconds(ref HeapDeclareTicks)} " +
            $"named={Interlocked.Exchange(ref HeapTexturesNamed, 0)} fenced={Interlocked.Exchange(ref HeapEncodersFenced, 0)} " +
            $"{FormatHeapCompareCounters()} " +
            $"stale_by=({Reasons(HeapStaleBy, "EachPass")}) no_stamp_by=({Reasons(HeapNoStampBy, "Dcc")}) " +
            $"many_aliases=({_imageCache.TakeManyAliases()})");
        Array.Clear(HeapStaleBy);
        Array.Clear(HeapNoStampBy);
        Array.Clear(HeapFullBy);
        return text;
    }

    private readonly HashSet<MetalCachedImage> _heapChangedImages = [];
    private readonly List<HeapEntry> _heapVisitedEntries = [];

    private readonly List<(ulong Start, ulong End)> _heapSetChanges = [];
    private long _heapListing;

    // The entries a pass has to look at: those on every pass, those whose stamp depends on an image that changed since the
    // view's last pass, and those whose stamp lies over an image that came or went since then. None when that is all of
    // them, and otherwise why every entry has to be looked at.
    private HeapFullPass CollectChangedHeapEntries(HeapArrayEntries entries, long changes, long imageSet)
    {
        _heapChangedImages.Clear();
        _heapVisitedEntries.Clear();
        _heapSetChanges.Clear();
        // What an image that comes or goes ends of a stamp (TryReacquireTextureViewHeld) is its page versions, or that its
        // image is still there. Both take an image whose bytes overlap the stamp's (StampReach), and the image set logs
        // each one's under its version, in the hold of the cache lock that changes the owner lists: a pass, which holds the
        // lock, has the range of every change it can meet.
        if (entries.CurrentImageSet != imageSet &&
            (!HeapSetRangesEnabled ||
             !_imageCache.CollectImageSetChanges(entries.CurrentImageSet, imageSet, _heapSetChanges, imagesOnly: true)))
        {
            return HeapFullPass.ImageSet;
        }

        if (!_imageCache.Epochs.TryGetChangedImages(entries.CurrentChanges, changes, _heapChangedImages))
        {
            return HeapFullPass.Changes;
        }

        var listing = ++_heapListing;
        foreach (var entry in entries.EachPass)
        {
            List(entry);
        }

        foreach (var image in _heapChangedImages)
        {
            if (entries.ByImage.TryGetValue(image, out var named))
            {
                foreach (var entry in named)
                {
                    List(entry);
                }
            }
        }

        _heapChangedImages.Clear();
        if (_heapSetChanges.Count != 0)
        {
            HeapSetPasses++;
            var before = _heapVisitedEntries.Count;
            var changed = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_heapSetChanges);
            var low = changed[0].Start;
            var high = changed[^1].End;
            var stamps = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(entries.StampRanges);
            for (var position = 0; position < stamps.Length; position++)
            {
                var (start, end) = stamps[position];
                if (start < high && low < end && OverlapsSorted(changed, start, end))
                {
                    List(entries.Entries[position]);
                }
            }

            HeapSetVisited += _heapVisitedEntries.Count - before;
        }

        return HeapFullPass.None;

        void List(HeapEntry entry)
        {
            if (entry.Listing != listing)
            {
                entry.Listing = listing;
                _heapVisitedEntries.Add(entry);
            }
        }
    }

    // Whether [start, end) meets one of the ranges, which are sorted by start and apart: only the last one that starts
    // before the end can.
    internal static bool OverlapsSorted(ReadOnlySpan<(ulong Start, ulong End)> ranges, ulong start, ulong end)
    {
        var low = 0;
        var high = ranges.Length;
        while (low < high)
        {
            var middle = (low + high) >>> 1;
            if (ranges[middle].Start < end)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low != 0 && ranges[low - 1].End > start;
    }

    // The bytes an image has to overlap for its coming or going to move the page versions of a stamp: the stamp's own,
    // rounded outward to the pages those versions count (MetalImagePageOwners.StampPageBytes).
    internal static (ulong Start, ulong End) StampReach(ulong address, ulong size)
    {
        var mask = MetalImagePageOwners.StampPageBytes - 1;
        return (address & ~mask, address + size > ulong.MaxValue - mask ? ulong.MaxValue : (address + size + mask) & ~mask);
    }

    // Files a resolved entry in its view's index under every image its stamp depends on.
    private void IndexHeapEntry(HeapEntry entry)
    {
        UnindexHeapEntry(entry);
        if (entry.Owner is not { } owner)
        {
            return;
        }

        if (entry.LookupEachPass || entry.Stamp is not { } stamp || !MetalImageCache.EndsOnlyWithItsImages(in stamp))
        {
            entry.IndexedEachPass = true;
            owner.EachPass.Add(entry);
        }

        // Also for an entry looked at on every pass: the index is what notes the uses of the view's images.
        if (entry.Stamp is { } dependent)
        {
            entry.IndexedStamp = dependent;
            owner.StampRanges[entry.OwnerPosition] = StampReach(dependent.RangeStart, dependent.RangeSize);
            var names = owner.Named.GetValueOrDefault(dependent.Image);
            owner.Named[dependent.Image] = names + 1;
            if (names == 0)
            {
                _imageCache.JoinSharedUse(dependent.Image, owner.Uses);
            }

            Add(owner, dependent.Image, entry);
            foreach (var other in dependent.Others ?? [])
            {
                Add(owner, other, entry);
            }
        }

        static void Add(HeapArrayEntries owner, MetalCachedImage image, HeapEntry entry)
        {
            if (!owner.ByImage.TryGetValue(image, out var named))
            {
                owner.ByImage.Add(image, named = new List<HeapEntry>(1));
            }

            named.Add(entry);
        }
    }

    private void UnindexHeapEntry(HeapEntry entry)
    {
        if (entry.Owner is not { } owner)
        {
            return;
        }

        if (entry.IndexedEachPass)
        {
            entry.IndexedEachPass = false;
            owner.EachPass.Remove(entry);
        }

        if (entry.IndexedStamp is { } stamp)
        {
            entry.IndexedStamp = null;
            owner.StampRanges[entry.OwnerPosition] = default;
            if (owner.Named.TryGetValue(stamp.Image, out var names))
            {
                if (names <= 1)
                {
                    owner.Named.Remove(stamp.Image);
                    _imageCache.LeaveSharedUse(stamp.Image, owner.Uses);
                }
                else
                {
                    owner.Named[stamp.Image] = names - 1;
                }
            }

            Remove(owner, stamp.Image, entry);
            foreach (var other in stamp.Others ?? [])
            {
                Remove(owner, other, entry);
            }
        }

        static void Remove(HeapArrayEntries owner, MetalCachedImage image, HeapEntry entry)
        {
            if (owner.ByImage.TryGetValue(image, out var named))
            {
                named.Remove(entry);
                if (named.Count == 0)
                {
                    owner.ByImage.Remove(image);
                }
            }
        }
    }

    private bool HeapTextureDeclared(ResourceSlotIdentifier identifier)
    {
        if (BindlessResidency is null)
        {
            return true;
        }

        var cached = _imageCache.GetImage(identifier);
        return cached.IsGpuModified || (cached.Shape.Usage & (Mtl.TextureUsageRenderTarget | Mtl.TextureUsageShaderWrite)) != 0;
    }

    // The words of the entry's record (8 for an image, an R128 T# padded with zeros; 4 for a sampler), or none when its
    // view has no such record or its memory cannot be read.
    private int ReadHeapRecord(HeapEntry entry, Span<uint> words)
    {
        if (entry.Region is not { } region || !region.Holds(entry.Index) || entry.Index - region.View.First >= region.View.Records)
        {
            return 0;
        }

        var count = checked((int)(region.Heap.DescriptorBytes / sizeof(uint)));
        var record = words[..count];
        if (region.Heap.PointeeOffset is null)
        {
            if (!TryReadHeapWords(region.View.DescriptorAddress(region.Heap, entry.Index - region.View.First), record))
            {
                return 0;
            }
        }
        else
        {
            var pointee = ReadHeapPointee(region.Heap, region.View, entry.Index - region.View.First, waitForWrites: true);
            if (entry.Pointee != pointee)
            {
                entry.Pointee = pointee;
                _heapPointeeSpansDirty = true;
            }

            // A null pointer, or a target that cannot be read, is a descriptor of zeros, as the record scan sees it.
            if (pointee is 0 or UnreadableHeapPointer || !TryReadHeapWords(pointee, record))
            {
                record.Clear();
            }
        }

        if (region.Heap is { Sampler: false, R128: true })
        {
            // An R128 T# is its four words; the rest of the T# is zero.
            words[count..8].Clear();
            count = 8;
        }

        return count;
    }

    private bool TryReadHeapWords(ulong address, Span<uint> words)
    {
        if (TryReadResidentGuestBytes(address, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words), clean: true))
        {
            return true;
        }

        // Bytes a recorded GPU write may still own: read word by word, which waits for the write.
        for (var word = 0; word < words.Length; word++)
        {
            if (!TryReadGuestWord(address + (ulong)word * sizeof(uint), out words[word]))
            {
                return false;
            }
        }

        return true;
    }

    // The address of the descriptor a pointer record leads to: 0 for a null pointer, UnreadableHeapPointer when the pointer
    // cannot be read (without waitForWrites, also while a recorded GPU write may own it). The shader loads the pointer
    // through the table's V#: a dword past its range reads zero, and a scalar load reads the dword-aligned address.
    private ulong ReadHeapPointee(in BindlessHeapDescriptor heap, in HeapView view, uint record, bool waitForWrites)
    {
        Span<uint> pointer = stackalloc uint[2];
        pointer.Clear();
        var offset = (ulong)record * view.Stride + view.FieldOffset;
        var dwords = heap.PointerDwordsInRange(offset);
        if (dwords == 0)
        {
            return 0;
        }

        var address = (heap.Base + (offset & ~3ul)) & DeviceAddressPaging.AddressMask & ~3ul;
        var read = waitForWrites
            ? TryReadHeapWords(address, pointer[..dwords])
            : TryReadResidentGuestBytes(address, System.Runtime.InteropServices.MemoryMarshal.AsBytes(pointer[..dwords]), clean: true);
        return read ? heap.PointeeAddress(pointer) : UnreadableHeapPointer;
    }

    // Whether a record that resolved to no texture, its words unchanged, could resolve now: a Permanent failure never, an
    // Unmapped one once its texels are mapped, a Lookup one once the image set moved. Looking every such record up again at
    // each compare was most of the cost of comparing a heap of tens of thousands of records.
    private bool RetryFailedHeapEntry(HeapEntry entry) => entry.Failure switch
    {
        HeapFailure.Permanent => false,
        HeapFailure.Unmapped => _imageCache.HoldsMappedTexels(entry.Request.Description),
        // Once a frame at most: a lookup that fails can make the image it then refuses, which moves the image set for every
        // other failed record.
        HeapFailure.Lookup => _imageCache.ImageSetVersion != entry.FailureImageSet && Interlocked.Read(ref _flips) != entry.FailureFrame,
        _ => true,
    };

    private void ResolveHeapEntry(HeapEntry entry)
    {
        HeapResolvedEntries++;
        DetachHeapEntry(entry);
        if (entry.Slot >= BindlessHeap.ImageKinds.Length)
        {
            WriteHeapSampler(entry);
            return;
        }

        var numericClass = HeapRecordClass(entry, entry.Words);
        ulong resourceId = 0;
        if (numericClass == ImageNumericClass.Unsupported)
        {
            HeapUnsupported++;
        }
        else if ((resourceId = AcquireHeapImage(entry, numericClass)) != 0)
        {
            HeapResolved++;
        }

        PublishHeapImage(entry, resourceId);
        NoteHeapEntryResolution(entry,
            retriable: !entry.Resolved && entry.Failure != HeapFailure.Permanent && numericClass != ImageNumericClass.Unsupported);
        // An element only the record scan made that resolves to no image is dropped: no shader asked for it, and a shader
        // that reads the record marks it again.
        if (!entry.Resolved && IsScanOnly(entry))
        {
            RemoveWrittenEntry(entry);
        }
    }

    // The numeric class of the texture an array of this slot holds for the record, or Unsupported when it holds none:
    // every class holds float textures, and the ones with integer forms hold integer textures too.
    private static ImageNumericClass HeapRecordClass(HeapEntry entry, ReadOnlySpan<uint> words)
    {
        var numericClass = words.Length == 8
            ? ResourceMaterializer.HeapImageNumericClass(words, entry.Region is { Heap.R128: true })
            : ImageNumericClass.Unsupported;
        return numericClass == ImageNumericClass.Float || BindlessHeap.HoldsIntegers(entry.Slot) ? numericClass : ImageNumericClass.Unsupported;
    }

    private static ShaderImageShape HeapImageShape(int slot, ImageNumericClass numericClass, bool r128)
    {
        var heapClass = BindlessHeap.ImageClasses[slot];
        var dimension = heapClass.Dimension;
        return new ShaderImageShape(
            Volume: dimension == ImageDimension.Dim3D,
            Arrayed: heapClass.Cube || dimension is ImageDimension.Dim1DArray or ImageDimension.Dim2DArray,
            Cube: heapClass.Cube,
            Storage: false,
            DynamicMip: false,
            NumericClass: numericClass switch
            {
                ImageNumericClass.Uint => TextureNumericClass.Uint,
                ImageNumericClass.Sint => TextureNumericClass.Sint,
                _ => TextureNumericClass.Float,
            },
            OneDimensional: dimension is ImageDimension.Dim1D or ImageDimension.Dim1DArray,
            R128: r128,
            DepthCompare: heapClass.Compare);
    }

    private static bool IsDepthViewFormat(GpuFormat format) =>
        format is GpuFormat.D16Unorm or GpuFormat.D32Sfloat or GpuFormat.D24UnormS8Uint or GpuFormat.D32SfloatS8Uint or GpuFormat.D16UnormS8Uint;

    // Finds the record's image the way a bindless table entry finds its texture (ResolveBindlessEntry); the texture's
    // gpuResourceID, or 0 when the record names no texture this array can hold.
    private ulong AcquireHeapImage(HeapEntry entry, ImageNumericClass numericClass)
    {
        // Set again below: on success, or while the texels are unmapped (a call record looks again once they are).
        entry.Request = default;
        entry.Failure = HeapFailure.None;
        TextureRequestResolution resolution;
        try
        {
            using (ImageRequestBuilders.RejectInvalidDescriptors())
            {
                resolution = ImageRequestBuilders.Texture(entry.Words,
                    HeapImageShape(entry.Slot, numericClass, entry.Region is { Heap.R128: true }));
            }
        }
        catch (TextureDescriptorRejectedException)
        {
            HeapRejected++;
            entry.Failure = HeapFailure.Permanent;
            return 0;
        }

        var request = resolution.Request;
        NoteHeapSpan(entry, in request);
        // The record of a table may hold no T# the guest uses (a record it has not filled, one whose memory it uses for
        // other data by now, or the T# of a texture it has unloaded): words whose texels are not all mapped are no image for
        // now (the shared rule, GuestImageTexels.HoldsMappedTexels: a streamed texture, FirstLevel above 0, needs only the
        // mapped prefix its resident levels lie in; upstream d06586e7f). The GPU reads a T# only when a shader samples it,
        // and a game samples no texture it has unloaded.
        if (!_imageCache.HoldsMappedTexels(request.Description))
        {
            // A call record can name the texture before the guest maps its backing (CallRecordElement looks again).
            entry.Request = request;
            if (ImageDescription.IsValidRange(request.Description.Data))
            {
                HeapUnbacked++;
                entry.Failure = HeapFailure.Unmapped;
            }
            else
            {
                HeapInvalid++;
                entry.Failure = HeapFailure.Permanent;
            }

            return 0;
        }

        // A record the scan resolved can change to words that are no T# a sample could read; until a shader marks it, the
        // element drops them as the scan does. A marked record's T# is looked up as is.
        if (IsScanOnly(entry) && !_imageCache.CanMakeImageOf(request))
        {
            HeapInvalid++;
            return 0;
        }

        // An element only the record scan made takes an image only when its lookup leaves the images the GPU writes over
        // the record's memory as they are: a lookup of another shape there would replace or copy such an image for a record
        // no shader reads. That record waits for a shader's mark; a texture streamed over another texture still resolves.
        if (IsScanOnly(entry) && !_imageCache.LookupLeavesGpuWrittenImages(request, resolution.ExactFormat))
        {
            HeapWrittenDeferred++;
            return 0;
        }

        var pagesBefore = _imageCache.RequestPageVersions(in request);
        var identifier = _imageCache.FindImage(ref request, resolution.ExactFormat);
        resolution = resolution with { Request = request };
        identifier = ImageRequestBuilders.ValidateTextureOwner(
            _imageCache.GetImage(identifier).Description, ResourceSlotIdentifier.Invalid, identifier, resolution);
        var image = _imageCache.GetImage(identifier);
        var view = request.View;
        // Depth-reference sampling needs a depth view; the view has the numeric class the shader reads the element by.
        if (!image.SupportsViewType(in view) ||
            ViewFormatRules.IsIntegerFormat(view.Format) != (numericClass != ImageNumericClass.Float) ||
            (BindlessHeap.ImageClasses[entry.Slot].Compare && !IsDepthViewFormat(view.Format)))
        {
            HeapViewMismatch++;
            // A depth-compare read of a T# whose format no depth surface has: no image will ever serve it.
            entry.Failure = BindlessHeap.ImageClasses[entry.Slot].Compare && entry.Words.Length >= 2 &&
                !GuestImageFormat.HasDepthEquivalent(GuestImageFormat.FormatOf(entry.Words))
                    ? HeapFailure.Permanent
                    : HeapFailure.Lookup;
            entry.FailureImageSet = _imageCache.ImageSetVersion;
            entry.FailureFrame = Interlocked.Read(ref _flips);
            return 0;
        }

        var textureRequest = request with { Role = ImageRole.Texture };
        entry.Texture = _imageCache.AcquireTextureViewForMemo(
            identifier, textureRequest, pagesBefore, out entry.ResourceId, out entry.Stamp);
        entry.StampRefusal = _imageCache.LastStampRefusal;
        if (entry.Texture == 0 || entry.ResourceId == 0)
        {
            entry.Texture = 0;
            entry.ResourceId = 0;
            entry.Stamp = null;
            entry.Failure = HeapFailure.Lookup;
            entry.FailureImageSet = _imageCache.ImageSetVersion;
            entry.FailureFrame = Interlocked.Read(ref _flips);
            return 0;
        }

        entry.Image = identifier;
        entry.Request = textureRequest;
        entry.Resolved = true;
        entry.NumericClass = numericClass;
        entry.Declared = HeapTextureDeclared(identifier);
        entry.LookupEachPass = request.Description.Metadata.Kind == MetadataKind.Dcc;
        NoteHeapEntryChanged(entry);
        IndexHeapEntry(entry);
        NoteHeapSpan(entry, image);
        return entry.ResourceId;
    }

    private void DetachHeapEntry(HeapEntry entry)
    {
        if (entry.Texture != 0 || entry.CountedTexture != 0)
        {
            NoteHeapEntryChanged(entry);
        }

        UnindexHeapEntry(entry);
        DropHeapSpan(entry);
        entry.Image = ResourceSlotIdentifier.Invalid;
        entry.Stamp = null;
        entry.Texture = 0;
        entry.ResourceId = 0;
        entry.Resolved = false;
    }

    // SHARPEMU_METAL_V2_HEAP_DEFERRED_PUBLISH=0 writes a resolved handle into the element table at once, as before.
    private static readonly bool DeferredHeapPublish =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_DEFERRED_PUBLISH") != "0";

    // SHARPEMU_METAL_V2_HEAP_DECLARED_RESIDENT=0 leaves the heap textures some pass writes to their encoders' declarations
    // alone, as before (CountHeapEntry).
    private static readonly bool HeapDeclaredResident =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HEAP_DECLARED_RESIDENT") != "0";

    /// <summary>Tests: how many textures the heap declares to its encoders, and how many of those are not resident.</summary>
    internal (int Declared, int NotResident) HeapDeclaredResidencyForTest =>
        (_heapDeclaredRefs.Count, _heapDeclaredRefs.Keys.Count(texture => BindlessResidency?.Holds(texture) != true));

    // Elements whose new handle waits for the command buffers committed before it was resolved, with the texture whose
    // handle the element still shows (0 for a null element).
    private readonly Dictionary<(int Slot, uint Index), (HeapEntry Entry, ulong ResourceId, ulong PublishAfter, nint Shown)> _heapPendingPublish = new();
    internal long HeapPublishesDeferred;

    /// <summary>Tests: the submission an element's new handle waits for; null when none waits.</summary>
    internal ulong? HeapPublishAfterForTest(int slot, uint index) =>
        _heapPendingPublish.TryGetValue((slot, index), out var pending) ? pending.PublishAfter : null;

    // The element table is shared memory the GPU reads while command buffers run. One committed before a texture was
    // resolved had it neither in the residency it ran with nor declared to its encoders, so a handle written under it reads
    // a texture that is not mapped: a GPU page fault, and with it everything that command buffer would have written (one
    // title at scene changes, where thousands of records resolve at once: its CPU then read garbage where the lost
    // results belonged). So the element keeps the handle it shows until those command buffers have completed, and the
    // texture behind that handle is held and declared until then. A null element is always safe, and so is one of a run
    // that no command in flight reads (BindlessHeapViewTable.Region.LastUseBefore).
    private void PublishHeapImage(HeapEntry entry, ulong resourceId)
    {
        var key = (entry.Slot, entry.Index);
        var shownId = ElementSpan(entry.Slot)[(int)entry.Index];
        // A call record's element (no region) may be read by any command buffer committed so far.
        var lastReader = entry.Region?.LastUseBefore(SubmissionSerial) ?? _previousSerial;
        if (resourceId == 0 || !DeferredHeapPublish || (HeapCompletedSerialForTest ?? CompletedSerial) >= lastReader || shownId == resourceId)
        {
            ForgetPendingHeapPublish(key);
            WriteHeapImage(entry.Slot, entry.Index, resourceId);
            entry.ShownTexture = resourceId == 0 ? 0 : entry.Texture;
            NoteHeapSpanShown(entry, resourceId != 0);
            return;
        }

        if (_heapPendingPublish.Remove(key, out var waiting))
        {
            // The element still shows what it showed before that one: the texture stays held. The same texture looked up again
            // (a compressed one is, by every submission) waits no longer than it did: it is resident since the first time,
            // and a wait that started over each time would last as long as the GPU stays behind.
            var publishAfter = waiting.ResourceId == resourceId ? Math.Min(waiting.PublishAfter, lastReader) : lastReader;
            _heapPendingPublish[key] = (entry, resourceId, publishAfter, waiting.Shown);
            KeepShownHeapSpan(waiting.Entry, entry);
            return;
        }

        var shown = shownId == 0 ? 0 : entry.ShownTexture;
        if (shownId != 0 && shown == 0)
        {
            // What the element shows is not known any more.
            WriteHeapImage(entry.Slot, entry.Index, 0);
        }

        HoldShownHeapTexture(shown);
        HoldShownHeapSpan(entry);
        _heapPendingPublish[key] = (entry, resourceId, lastReader, shown);
        HeapPublishesDeferred++;
    }

    // Writes the waiting handles whose earlier command buffers have completed.
    private void PublishReadyHeapImages()
    {
        if (_heapPendingPublish.Count == 0)
        {
            return;
        }

        var completed = HeapCompletedSerialForTest ?? CompletedSerial;
        List<(int Slot, uint Index)>? ready = null;
        foreach (var (key, pending) in _heapPendingPublish)
        {
            if (pending.PublishAfter <= completed)
            {
                (ready ??= []).Add(key);
            }
        }

        foreach (var key in ready ?? [])
        {
            var pending = _heapPendingPublish[key];
            _heapPendingPublish.Remove(key);
            var held = _heapEntries.TryGetValue(key, out var entry) && ReferenceEquals(entry, pending.Entry) ||
                pending.Entry.Region is null;
            if (held && pending.Entry.ResourceId == pending.ResourceId && pending.Entry.Texture != 0)
            {
                WriteHeapImage(key.Slot, key.Index, pending.ResourceId);
                pending.Entry.ShownTexture = pending.Entry.Texture;
                NoteHeapSpanShown(pending.Entry, shown: true);
            }
            else
            {
                DropShownHeapSpan(pending.Entry);
            }

            LetGoOfShownHeapTexture(pending.Shown);
        }
    }

    // The element is written by someone else: what waited for it is dropped.
    private void ForgetPendingHeapPublish((int Slot, uint Index) key)
    {
        if (_heapPendingPublish.Remove(key, out var pending))
        {
            DropShownHeapSpan(pending.Entry);
            LetGoOfShownHeapTexture(pending.Shown);
        }
    }

    // A texture an element still shows although its entry holds another one: declared with the heap's own.
    private void HoldShownHeapTexture(nint texture)
    {
        if (texture == 0)
        {
            return;
        }

        var count = _heapDeclaredRefs.GetValueOrDefault(texture);
        _heapDeclaredRefs[texture] = count + 1;
        if (count == 0)
        {
            if (HeapDeclaredResident)
            {
                BindlessResidency?.Add(texture);
            }

            HoldHeapTexture(texture);
            _heapDeclaredSetChanged = true;
            _heapTextureSetChanged = true;
            _heapTexturesChanged = true;
        }
    }

    private void LetGoOfShownHeapTexture(nint texture)
    {
        if (texture == 0 || !_heapDeclaredRefs.TryGetValue(texture, out var count))
        {
            return;
        }

        if (count > 1)
        {
            _heapDeclaredRefs[texture] = count - 1;
            return;
        }

        _heapDeclaredRefs.Remove(texture);
        LetGoOfHeapTexture(texture);
        _heapDeclaredSetChanged = true;
        _heapTextureSetChanged = true;
        _heapTexturesChanged = true;
    }

    // The element's handle, with its numeric class for the shaders: a handle is cleared before its class changes and
    // written after, so a shader never reads a texture through the declaration of another class.
    private void WriteHeapImage(int slot, uint index, ulong resourceId)
    {
        var elements = ElementSpan(slot);
        Volatile.Write(ref elements[(int)index], 0UL);
        WriteHeapElementClass(index);
        if (resourceId != 0)
        {
            Interlocked.MemoryBarrier();
            Volatile.Write(ref elements[(int)index], resourceId);
        }
    }

    // The numeric class of the element at index: that of the integer view an array holds there (the arrays hold views of
    // one record at an index, and one call record image at a call record index), or float.
    private void WriteHeapElementClass(uint index)
    {
        var code = 0u;
        if (index >= BindlessHeap.CallRecordFirstIndex && _callRecordImages.TryGetValue(index, out var record) && record.Resolved)
        {
            code = BindlessHeap.ClassCode(record.NumericClass);
        }

        for (var slot = 0; slot < BindlessHeap.ImageKinds.Length && code == 0; slot++)
        {
            if (_heapEntries.TryGetValue((slot, index), out var entry) && entry.Resolved)
            {
                code = BindlessHeap.ClassCode(entry.NumericClass);
            }
        }

        var word = (int)(index >> (int)BindlessHeap.ClassWordShift);
        var shift = (int)((index & (BindlessHeap.ClassesPerWord - 1)) * BindlessHeap.ClassBits);
        var classes = (_heapClasses[word] & ~(BindlessHeap.ClassMask << shift)) | (code << shift);
        if (classes == _heapClasses[word])
        {
            return;
        }

        _heapClasses[word] = classes;
        // After the request flag (BindlessHeap.ClassWordBase), where the shaders read them (Gen5MslTranslator.HeapElementClass).
        Volatile.Write(ref FeedbackWords[(int)BindlessHeap.ClassWordBase + word], classes);
    }

    private void WriteHeapSampler(HeapEntry entry)
    {
        var resourceId = _heapNullSamplerId;
        if (entry.Words.Length == 4 && !(entry.Words[0] == 0xFEFEFEFE && entry.Words[1] == 0xFEFEFEFE))
        {
            Span<uint> native = stackalloc uint[4] { entry.Words[0], entry.Words[1], entry.Words[2], entry.Words[3] };
            if (entry.Slot != BindlessHeap.CompareSamplerSlot)
            {
                native[0] &= ~(0x7u << 12);
            }

            // A heap S# is chosen at run time, so no program is specialized to reduce it.
            NoteSamplerReduction(new SamplerDescriptorWords(native), integerView: false, shaderReduction: 0);
            if (GetSampler(new SamplerDescriptorWords(native), integerView: false, out var found) != 0 && found != 0)
            {
                resourceId = found;
                entry.Resolved = true;
            }
        }

        Volatile.Write(ref ElementSpan(entry.Slot)[(int)entry.Index], resourceId);
    }

    // The stage's heap views, once its program's layout reads the heap: prepared before its images (PrepareBindings).
    private void PrepareHeapViews(MetalStageBindings stage, BindingLayout layout, ResourceSnapshot snapshot)
    {
        if (!BindlessHeapEnabled)
        {
            throw Fatal($"A program reads bindless heap records with the heap off (SHARPEMU_METAL_BINDLESS_HEAP=0): hash=0x{stage.Program.Hash:X16}.");
        }

        if (snapshot.Heaps.Length != layout.HeapViewCount)
        {
            throw Fatal(
                $"The heap views do not match the layout: views={snapshot.Heaps.Length} layout={layout.HeapViewCount} " +
                $"hash=0x{stage.Program.Hash:X16}.");
        }

        PrepareBindlessHeap();
        var count = checked((int)(layout.HeapViewCount * HeapView.DwordCount));
        if (stage.HeapViews.Length < count)
        {
            stage.HeapViews = new uint[count];
        }

        WriteHeapViews(snapshot.Heaps, stage.Program.HeapImageArrays, stage.Program.HeapSamplerArrays, stage.HeapViews.AsSpan(0, count));
    }

    // The heap buffers named to the encoders, and its textures resident or declared, for a stage that reads the heap.
    private void BindBindlessHeap()
    {
        NoteUsedResource(_heapElements, Mtl.ResourceUsageRead);
        NoteUsedResource(_heapFeedback, Mtl.ResourceUsageRead | Mtl.ResourceUsageWrite);
        if (_heapTexturesChanged)
        {
            _heapTexturesChanged = false;
            var residency = BindlessResidency;
            if (!HeapIncremental)
            {
                // SHARPEMU_METAL_V2_HEAP_INCREMENTAL=0: every entry counted again from nothing, as before.
                foreach (var entry in _heapEntries.Values.Concat(_callRecordEntries.Values))
                {
                    if (!entry.CountQueued)
                    {
                        entry.CountQueued = true;
                        _heapChangedEntries.Add(entry);
                    }
                }

                foreach (var texture in _heapDeclaredRefs.Keys)
                {
                    LetGoOfHeapTexture(texture);
                }

                _heapDeclaredRefs.Clear();
                _heapResidentRefs.Clear();
                foreach (var entry in _heapChangedEntries)
                {
                    entry.CountedTexture = 0;
                }

                _heapDeclaredSetChanged = true;
                _heapTextureSetChanged = true;
            }

            // The heap's records and the call records' (MetalRenderHost.ShaderCalls.cs) that changed since the last bind.
            foreach (var entry in _heapChangedEntries)
            {
                entry.CountQueued = false;
                CountHeapEntry(entry, residency);
            }

            _heapChangedEntries.Clear();
            residency?.Commit();
            if (_heapDeclaredSetChanged)
            {
                _heapDeclaredSetChanged = false;
                _heapTextures.Declared.Clear();
                _heapTextures.Declared.AddRange(_heapDeclaredRefs.Keys);
                // The encoder has not been told about these yet.
                _heapTextures.DeclaredSignature++;
                _heapTextures.DeclaredEncoder = -1;
            }
        }

        if (BindlessResidency is null || BindlessResidency.PruneDue)
        {
            RefreshHeapTextureList();
        }

        if (!_bindlessDeclarations.Contains(_heapTextures))
        {
            _bindlessDeclarations.Add(_heapTextures);
            BindlessDeclaredTextures += _heapTextures.Declared.Count;
        }

        BindlessResidency?.PruneIfDue(BindlessResidencyTables, SubmissionSerial, CompletedSerial);
    }

    // Every texture the heap names, for the residency prune (the only reader of _heapTextures.Textures): made when the
    // set changed, right before a prune reads it.
    private void RefreshHeapTextureList()
    {
        if (!_heapTextureSetChanged)
        {
            return;
        }

        _heapTextureSetChanged = false;
        var textures = new nint[_heapDeclaredRefs.Count + _heapResidentRefs.Count];
        _heapDeclaredRefs.Keys.CopyTo(textures, 0);
        _heapResidentRefs.Keys.CopyTo(textures, _heapDeclaredRefs.Count);
        _heapTextures.Textures = textures;
    }

    // Textures the declared list no longer names, with the submission whose encoders may still have been told of them.
    private readonly Queue<(ulong Serial, nint Texture)> _heapLetGo = new();

    private void LetGoOfHeapTexture(nint texture)
    {
        _heapLetGo.Enqueue((SubmissionSerial, texture));
        _heapSparseDeclared.Remove(texture);
    }

    // A texture joins the declared list.
    private void HoldHeapTexture(nint texture)
    {
        MetalNative.Send(texture, SelRetain);
        if (MetalNative.SendBool(texture, SelIsSparse))
        {
            _heapSparseDeclared.Add(texture);
        }
    }

    // The heap textures some pass writes need not be named to an encoder while a fence orders every encoder behind the ones
    // before it. The residency set makes them resident (HeapDeclaredResident); what naming them again adds is Metal's own
    // hazard tracking, which orders the encoder behind each earlier one that wrote one of them. The encoder fence does that for
    // all of them: every encoder of this backend that can write a texture updates it as it ends, and every one waits for it as
    // it begins (WaitForPreviousEncoder), in command buffer order. One open-world title named some thousand textures to
    // each of 190 compute encoders a frame. Inside an encoder nothing changes: naming a texture orders no two dispatches of a
    // concurrent one, or draws of a pass; the barriers do (OrderGuestDispatch, RecordMemoryBarrier).
    // Named as before:
    //  * the sparse ones (_heapSparseDeclared): their memory is mapped by a resource state encoder, which has no fence;
    //  * all of them to a serial compute encoder, which orders its dispatches by what they name and records no barrier, to an
    //    encoder of the hoist queue (_openOnHoist), which is no part of the fence's order, and without the fence or the set.
    // Tests set it: the live switch otherwise (SHARPEMU_METAL_V2_HEAP_FENCE_ORDERED).
    internal bool? HeapFenceOrderedForTest { get; set; }

    private readonly HashSet<nint> _heapSparseDeclared = [];
    private static readonly nint SelIsSparse = MetalNative.Selector("isSparse");

    // Report counters (worker): heap textures named to encoders, and encoders that were named the sparse ones only.
    internal long HeapTexturesNamed, HeapEncodersFenced;

    // The worker's time in the passes over a view's entries, with what they looked up again, and in naming the heap's textures.
    internal long HeapPassTicks, HeapDeclareTicks;

    private static long TakeMicroseconds(ref long ticks) =>
        Interlocked.Exchange(ref ticks, 0) * 1_000_000 / System.Diagnostics.Stopwatch.Frequency;

    private bool HeapOrderedByFence(bool graphics) =>
        (HeapFenceOrderedForTest ?? SharpEmu.HLE.Diagnostics.LiveSwitches.HeapFenceOrdered.Value != 0) && HeapDeclaredResident &&
        BindlessResidency is not null && EncoderOrdering == EncoderOrderingMode.Fence && !_openOnHoist &&
        (graphics || _computeEncoderConcurrent);

    private void ReleaseLetGoHeapTextures()
    {
        while (_heapLetGo.TryPeek(out var first) && first.Serial <= CompletedSerial)
        {
            MetalNative.SendVoid(_heapLetGo.Dequeue().Texture, SelRelease);
        }
    }

    // An entry's texture or classification changed: it is counted again at the next bind.
    private void NoteHeapEntryChanged(HeapEntry entry)
    {
        if (!entry.CountQueued)
        {
            entry.CountQueued = true;
            _heapChangedEntries.Add(entry);
        }

        _heapTexturesChanged = true;
    }

    // Moves an entry's count from what it was counted as to what it is now. A texture first named resident-only joins the
    // residency set here; one no entry names any more stays in it until the prune finds no table naming it.
    private void CountHeapEntry(HeapEntry entry, BindlessTextureResidency? residency)
    {
        var texture = entry.Texture;
        var declared = entry.Declared || residency is null;
        if (entry.CountedTexture == texture && entry.CountedDeclared == declared)
        {
            return;
        }

        if (entry.CountedTexture != 0)
        {
            var refs = entry.CountedDeclared ? _heapDeclaredRefs : _heapResidentRefs;
            if (refs.TryGetValue(entry.CountedTexture, out var count))
            {
                if (count <= 1)
                {
                    refs.Remove(entry.CountedTexture);
                    if (entry.CountedDeclared)
                    {
                        LetGoOfHeapTexture(entry.CountedTexture);
                    }

                    _heapTextureSetChanged = true;
                    _heapDeclaredSetChanged |= entry.CountedDeclared;
                }
                else
                {
                    refs[entry.CountedTexture] = count - 1;
                }
            }
        }

        entry.CountedTexture = texture;
        entry.CountedDeclared = declared;
        if (texture == 0)
        {
            return;
        }

        var into = declared ? _heapDeclaredRefs : _heapResidentRefs;
        var current = into.GetValueOrDefault(texture);
        into[texture] = current + 1;
        if (current == 0)
        {
            _heapTextureSetChanged = true;
            if (declared)
            {
                // Held while the list names it: a texture of an array the stages at hand do not read is not noted as used,
                // so the cache may free its image before the entry is looked at again.
                HoldHeapTexture(texture);
                _heapDeclaredSetChanged = true;
            }

            // Declared textures are resident as well. An encoder is only told of the textures the heap names when it is
            // recorded, while a handle can reach the element table later, under an earlier encoder of the same command
            // buffer (PublishHeapImage waits for the command buffers before this one, not for the encoders in it): read
            // there, a texture that was only declared to the encoders after it is a GPU page fault.
            if (!declared || HeapDeclaredResident)
            {
                residency?.Add(texture);
            }
        }
    }

    private ulong RequireHeapAddress(ulong address, MetalStageBindings stage) =>
        address != 0
            ? address
            : throw Fatal($"A program reads bindless heap records before the heap exists: hash=0x{stage.Program.Hash:X16}.");

    // Every device table whose textures the residency set keeps: the bindless image tables', and the heap's.
    private IEnumerable<BindlessDeviceTable> BindlessResidencyTables =>
        HeapCreated ? _bindlessTables.Values.Append(_heapTextures) : _bindlessTables.Values;
}
