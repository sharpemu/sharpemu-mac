// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

// Generational slots for cached images: the shared engine only ever holds
// ResourceSlotIdentifier values, so a slot can be erased while an identifier for it
// is still in flight and the stale identifier simply stops resolving.
internal sealed class MetalImageSlots
{
    private readonly List<MetalCachedImage?> _entries = new();
    private readonly List<uint> _generations = new();
    private readonly Stack<int> _free = new();

    public int Count { get; private set; }

    public MetalCachedImage this[ResourceSlotIdentifier identifier] =>
        TryGet(identifier) ?? throw GpuFatal.Fatal(
            $"The image slot is no longer live: index={identifier.Index} generation={identifier.Generation}.");

    public MetalCachedImage? TryGet(ResourceSlotIdentifier identifier)
    {
        var index = (int)identifier.Index;
        if (identifier.Generation == 0 || index >= _entries.Count || _generations[index] != identifier.Generation)
        {
            return null;
        }

        return _entries[index];
    }

    public ResourceSlotIdentifier Insert(MetalCachedImage image)
    {
        if (_free.TryPop(out var index))
        {
            _entries[index] = image;
            Count++;
            return new ResourceSlotIdentifier((uint)index, _generations[index]);
        }

        index = _entries.Count;
        // Generation 0 never identifies a live slot, so a fresh slot starts at 1.
        _entries.Add(image);
        _generations.Add(1);
        Count++;
        return new ResourceSlotIdentifier((uint)index, 1);
    }

    public void Erase(ResourceSlotIdentifier identifier)
    {
        var index = (int)identifier.Index;
        if (index >= _entries.Count || _generations[index] != identifier.Generation || _entries[index] is null)
        {
            return;
        }

        _entries[index] = null;
        _generations[index] = _generations[index] + 1 == 0 ? 1u : _generations[index] + 1;
        _free.Push(index);
        Count--;
    }

    public void ForEach(Action<ResourceSlotIdentifier, MetalCachedImage> visit)
    {
        for (var index = 0; index < _entries.Count; index++)
        {
            if (_entries[index] is { } image)
            {
                visit(new ResourceSlotIdentifier((uint)index, _generations[index]), image);
            }
        }
    }
}

// The images that own one 1 MiB guest page, in a sparse two-level lookup that a query
// never allocates a bucket for, and beside it a count of the live owners of each
// 64 KiB page, which lets a CPU write on the faulting thread skip the cache lock when
// no image covers the bytes it touches.
//
// The lists are read and written only under the image cache lock. The counts are
// written only under it too, but read without it, and they stay correct for such a
// reader because of the order Add and Remove keep:
//
//  * Add raises the counts before the image goes into any owner list. Nothing finds an
//    image except through those lists, and the cache arms an image's page watch only
//    after it is registered, so by the time a lookup can return the image or a store
//    can fault on its watch, every count over its bytes is already non-zero. Each
//    increment is a full fence, so no later store can be seen ahead of it.
//  * Remove takes the image out of every list before it lowers the counts, and the
//    cache drops the page watch before either. An image a count no longer shows is
//    one no lookup can find and no watch can report.
//
// So a reader that sees zero over a range sees what a locked lookup at that moment
// would have found: no image over those bytes. The count only gates the lock; the
// locked path still asks the lists and the byte and page overlap tests. A count page
// spans whole 4 KiB tracker pages, so the page-granular overlap a fault uses can never
// reach an image the count does not show.
internal sealed class MetalImagePageOwners
{
    public const int PageBits = 20;
    // The space the GPU memory trackers cover: an image the engine may describe is never outside the index.
    public const int AddressSpaceBits = SharpEmu.HLE.GpuMemory.TrackerLayout.SpaceBits;
    public const int FirstLevelBits = AddressSpaceBits - 30;
    public const int SecondLevelBits = AddressSpaceBits - FirstLevelBits - PageBits;
    public const int BucketEntries = 1 << SecondLevelBits;
    public const ulong PageCount = 1UL << (AddressSpaceBits - PageBits);
    public const ulong AddressSpaceSize = 1UL << AddressSpaceBits;

    // Finer than the owner lists: a command buffer the guest builds next to a texture
    // shares its 1 MiB page often enough to send every store through the lock.
    public const int CountPageBits = 16;
    private const int CountLeafBits = 12;
    private const int CountRootBits = AddressSpaceBits - CountPageBits - CountLeafBits;
    private const ulong CountLeafMask = (1UL << CountLeafBits) - 1;

    private readonly List<ResourceSlotIdentifier>?[]?[] _firstLevel =
        new List<ResourceSlotIdentifier>?[]?[1 << FirstLevelBits];

    // How many times each page's owner list changed. A memo of a lookup over a range is stale
    // once the sum over its pages moved (they only grow, so an equal sum is no change).
    private readonly long[]?[] _versions = new long[]?[1 << FirstLevelBits];

    // Live owners per 64 KiB page. A leaf, once published, is never replaced or freed,
    // so a lock-free reader that finds it may keep reading it.
    private readonly int[]?[] _liveOwners = new int[]?[1 << CountRootBits];

    // How many of a leaf's counts are not zero, per block of 4 MiB: a written range of hundreds of megabytes, asked about twice
    // by each dispatch that binds it, read the count of every one of its pages. Published with its leaf.
    private const int CountBlockBits = 6;
    private readonly int[]?[] _liveBlocks = new int[]?[1 << CountRootBits];

    // Images smaller than an owner page are listed per 64 KiB fine page instead (SHARPEMU_METAL_V2_IMAGE_FINE_PAGES=0 lists
    // every image per 1 MiB page, as before): Ghost of Tsushima's texture pool packs hundreds of small images into each
    // 1 MiB page, and a lookup there walked all of them; a large image, listed per 1 MiB page, is still walked once per
    // page of a large range. _fineMasks marks, per 1 MiB page, which of its sixteen fine pages list an owner, so a range -
    // a render target's, say, over pages a few small images share - walks only those. Versions stay per 1 MiB page.
    public static readonly bool FinePagesEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_IMAGE_FINE_PAGES") != "0";
    public const int FinePageBits = CountPageBits;
    private const int FineSecondLevelBits = AddressSpaceBits - FirstLevelBits - FinePageBits;
    private const int FineBucketEntries = 1 << FineSecondLevelBits;
    private const ulong FineMaxBytes = 1UL << PageBits;
    private const int FinePagesPerPage = 1 << (PageBits - FinePageBits);
    private readonly List<ResourceSlotIdentifier>?[]?[] _fineFirstLevel =
        new List<ResourceSlotIdentifier>?[]?[1 << FirstLevelBits];
    private readonly ushort[]?[] _fineMasks = new ushort[]?[1 << FirstLevelBits];

    public static bool IsFine(ulong size) => FinePagesEnabled && size < FineMaxBytes;

    /// <summary>The fine owners listed over a 64 KiB page (images smaller than an owner page).</summary>
    public List<ResourceSlotIdentifier>? FindFine(ulong finePage) =>
        finePage < (1UL << (AddressSpaceBits - FinePageBits)) && _fineFirstLevel[finePage >> FineSecondLevelBits] is { } bucket
            ? bucket[finePage & (FineBucketEntries - 1)]
            : null;

    /// <summary>Which fine pages of this 1 MiB page list an image smaller than an owner page: bit i, the i-th 64 KiB.</summary>
    public ushort FineMask(ulong page) =>
        IsValidPage(page) && _fineMasks[page >> SecondLevelBits] is { } bucket ? bucket[page & (BucketEntries - 1)] : (ushort)0;

    /// <summary>Whether any image smaller than an owner page is listed inside this 1 MiB page.</summary>
    public bool HasFineOwners(ulong page) => FineMask(page) != 0;

    /// <summary>
    /// The fine pages of an owner page that <c>[address, address + size)</c> covers, as <see cref="FineMask"/> bits:
    /// bit i for the i-th 64 KiB. A tracker page lies inside one fine page, so a page-granular query finds every
    /// image it shares a tracker page with on these fine pages too.
    /// </summary>
    public static uint FineBitsCovered(ulong page, ulong address, ulong size)
    {
        var pageStart = page << PageBits;
        var start = Math.Max(address, pageStart);
        var end = Math.Min(address + size, pageStart + (1UL << PageBits));
        if (end <= start)
        {
            return 0;
        }

        var from = (int)((start - pageStart) >> FinePageBits);
        var to = (int)((end - 1 - pageStart) >> FinePageBits);
        return ((2u << to) - 1) & ~((1u << from) - 1);
    }

    private void AddFine(ulong address, ulong size, ResourceSlotIdentifier imageIdentifier, int delta)
    {
        var first = address >> FinePageBits;
        var last = (address + size - 1) >> FinePageBits;
        for (var finePage = first; finePage <= last; finePage++)
        {
            ref var bucket = ref _fineFirstLevel[finePage >> FineSecondLevelBits];
            var page = finePage >> (PageBits - FinePageBits);
            ref var masks = ref _fineMasks[page >> SecondLevelBits];
            var bit = (ushort)(1 << (int)(finePage & (FinePagesPerPage - 1)));
            if (delta > 0)
            {
                bucket ??= new List<ResourceSlotIdentifier>?[FineBucketEntries];
                (bucket[finePage & (FineBucketEntries - 1)] ??= new List<ResourceSlotIdentifier>(4)).Add(imageIdentifier);
                masks ??= new ushort[BucketEntries];
                masks[page & (BucketEntries - 1)] |= bit;
            }
            else if (bucket?[finePage & (FineBucketEntries - 1)] is { } owners && owners.Remove(imageIdentifier) &&
                owners.Count == 0 && masks is not null)
            {
                masks[page & (BucketEntries - 1)] &= (ushort)~bit;
            }
        }

        for (var page = address >> PageBits; page <= (address + size - 1) >> PageBits; page++)
        {
            BumpVersion(page);
        }
    }

    public static bool IsValidPage(ulong page) => page < PageCount;

    public List<ResourceSlotIdentifier>? Find(ulong page) =>
        IsValidPage(page) && _firstLevel[page >> SecondLevelBits] is { } bucket
            ? bucket[page & (BucketEntries - 1)]
            : null;

    private long _additions;

    /// <summary>
    /// Moves with every image added, once its pages are counted. A range <see cref="MayHaveOwners"/> found free after this
    /// was read stays free until it moves: an image that leaves only frees pages. (The cache's image-set version moves before
    /// a new image is counted, so it cannot vouch for that.)
    /// </summary>
    public long Additions => Volatile.Read(ref _additions);

    private long _changes;

    /// <summary>
    /// Moves with every image added or removed, after the owner lists and all their versions. A range's version sum read under
    /// the image cache lock is still the same while this is, also without the lock.
    /// </summary>
    public long Changes => Volatile.Read(ref _changes);

    // Caller holds the image cache lock: one writer at a time.
    private void NoteChange() => Volatile.Write(ref _changes, _changes + 1);

    /// <summary>
    /// Registers an image over <c>[address, address + size)</c>: counts first, then the
    /// owner lists. Caller holds the image cache lock.
    /// </summary>
    public void Add(ulong address, ulong size, ResourceSlotIdentifier imageIdentifier)
    {
        if (!TryGetPageRange(address, size, out var first, out var lastExclusive))
        {
            throw GpuFatal.Fatal(
                $"The owner-table range is outside the guest address space: address=0x{address:X16} size=0x{size:X}.");
        }

        AdjustLiveOwners(address, size, 1);
        Interlocked.Increment(ref _additions);
        if (IsFine(size))
        {
            AddFine(address, size, imageIdentifier, 1);
            BumpStampVersions(address, size);
            NoteChange();
            return;
        }

        for (var page = first; page < lastExclusive; page++)
        {
            GetOrCreate(page).Add(imageIdentifier);
            BumpVersion(page);
        }

        BumpStampVersions(address, size);
        NoteChange();
    }

    /// <summary>
    /// Unregisters an image added over the same range: the owner lists first, then the
    /// counts. Caller holds the image cache lock.
    /// </summary>
    public void Remove(ulong address, ulong size, ResourceSlotIdentifier imageIdentifier)
    {
        if (!TryGetPageRange(address, size, out var first, out var lastExclusive))
        {
            return;
        }

        if (IsFine(size))
        {
            AddFine(address, size, imageIdentifier, -1);
        }
        else
        {
            for (var page = first; page < lastExclusive; page++)
            {
                Find(page)?.Remove(imageIdentifier);
                BumpVersion(page);
            }
        }

        BumpStampVersions(address, size);
        NoteChange();
        AdjustLiveOwners(address, size, -1);
    }

    // Texture memo stamps (MetalImageCache.TextureMemoStamp) ask whether an image came or went over their bytes. The owner
    // versions above count per 1 MiB page, so a stamp over part of a page went stale whenever any image anywhere in that
    // page did: one title's heap textures sit beside streamed and transient images, and ~210 of them a
    // submission were looked up again in full (a fifth of its GPU worker). These count finer: per 1 MiB page an image
    // covers whole (_wholeVersions), and per 64 KiB fine page inside a page an image covers only in part (_fineVersions),
    // so StampVersionSum moves only for an image within 64 KiB of the stamp's bytes. They only grow, as the others do.
    // SHARPEMU_METAL_V2_FINE_STAMP_VERSIONS=0 has stamps read the 1 MiB versions again.
    public static readonly bool FineStampVersions =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_FINE_STAMP_VERSIONS") != "0";

    /// <summary>The bytes a stamp's versions answer for beside its own: they can move only for an image that overlaps the
    /// stamp's range rounded outward to this many (<see cref="StampVersionSum"/>).</summary>
    public static ulong StampPageBytes => 1UL << (FineStampVersions ? FinePageBits : PageBits);

    private readonly long[]?[] _wholeVersions = new long[]?[1 << FirstLevelBits];
    private readonly long[]?[] _fineVersions = new long[]?[1 << (AddressSpaceBits - FinePageBits - FineSecondLevelBits)];

    private void BumpStampVersions(ulong address, ulong size)
    {
        if (!FineStampVersions || !TryGetPageRange(address, size, out var first, out var lastExclusive))
        {
            return;
        }

        var end = address + size;
        for (var page = first; page < lastExclusive; page++)
        {
            var pageStart = page << PageBits;
            if (address <= pageStart && end >= pageStart + (1UL << PageBits))
            {
                Bump(_wholeVersions, page, SecondLevelBits, BucketEntries);
                continue;
            }

            var firstFine = Math.Max(address, pageStart) >> FinePageBits;
            var lastFine = (Math.Min(end, pageStart + (1UL << PageBits)) - 1) >> FinePageBits;
            for (var finePage = firstFine; finePage <= lastFine; finePage++)
            {
                Bump(_fineVersions, finePage, FineSecondLevelBits, FineBucketEntries);
            }
        }
    }

    private static void Bump(long[]?[] levels, ulong index, int secondLevelBits, int bucketEntries)
    {
        ref var bucket = ref levels[index >> secondLevelBits];
        bucket ??= new long[bucketEntries];
        Volatile.Write(ref bucket[index & (ulong)(bucketEntries - 1)], bucket[index & (ulong)(bucketEntries - 1)] + 1);
    }

    private static long Read(long[]?[] levels, ulong index, int secondLevelBits, int bucketEntries) =>
        Volatile.Read(ref levels[index >> secondLevelBits]) is { } bucket
            ? Volatile.Read(ref bucket[index & (ulong)(bucketEntries - 1)])
            : 0;

    /// <summary>
    /// <see cref="VersionSum"/> for a texture memo stamp: equal sums mean no image was added or removed within 64 KiB of
    /// the range's bytes. A 1 MiB page the range covers whole reads its owner version (any image there overlaps the range);
    /// a page it covers in part reads the versions of images covering that page whole and of the 64 KiB pages it covers.
    /// </summary>
    public long StampVersionSum(ulong address, ulong size)
    {
        if (!FineStampVersions)
        {
            return VersionSum(address, size);
        }

        if (!TryGetPageRange(address, size, out var first, out var lastExclusive))
        {
            return 0;
        }

        var end = address + size;
        long sum = 0;
        for (var page = first; page < lastExclusive; page++)
        {
            var pageStart = page << PageBits;
            if (address <= pageStart && end >= pageStart + (1UL << PageBits))
            {
                sum += Read(_versions, page, SecondLevelBits, BucketEntries);
                continue;
            }

            sum += Read(_wholeVersions, page, SecondLevelBits, BucketEntries);
            var firstFine = Math.Max(address, pageStart) >> FinePageBits;
            var lastFine = (Math.Min(end, pageStart + (1UL << PageBits)) - 1) >> FinePageBits;
            for (var finePage = firstFine; finePage <= lastFine; finePage++)
            {
                sum += Read(_fineVersions, finePage, FineSecondLevelBits, FineBucketEntries);
            }
        }

        return sum;
    }

    private void BumpVersion(ulong page)
    {
        ref var bucket = ref _versions[page >> SecondLevelBits];
        bucket ??= new long[BucketEntries];
        Volatile.Write(ref bucket[page & (BucketEntries - 1)], bucket[page & (BucketEntries - 1)] + 1);
    }

    /// <summary>
    /// The sum of the owner-list change counts over the pages of the range: equal sums mean no
    /// image was added to or removed from any of them in between. Changes happen under the image
    /// cache lock; a reader without it may see an older sum, never a newer one paired with older lists.
    /// </summary>
    public long VersionSum(ulong address, ulong size)
    {
        if (!TryGetPageRange(address, size, out var first, out var lastExclusive))
        {
            return 0;
        }

        long sum = 0;
        for (var page = first; page < lastExclusive; page++)
        {
            if (Volatile.Read(ref _versions[page >> SecondLevelBits]) is { } bucket)
            {
                sum += Volatile.Read(ref bucket[page & (BucketEntries - 1)]);
            }
        }

        return sum;
    }

    private List<ResourceSlotIdentifier> GetOrCreate(ulong page)
    {
        ref var bucket = ref _firstLevel[page >> SecondLevelBits];
        bucket ??= new List<ResourceSlotIdentifier>?[BucketEntries];
        return bucket[page & (BucketEntries - 1)] ??= new List<ResourceSlotIdentifier>(4);
    }

    // Caller holds the image cache lock, so the counts have one writer at a time.
    private void AdjustLiveOwners(ulong address, ulong size, int delta)
    {
        var first = address >> CountPageBits;
        var last = (address + size - 1) >> CountPageBits;
        for (var page = first; page <= last; page++)
        {
            ref var leaf = ref _liveOwners[page >> CountLeafBits];
            if (leaf is null)
            {
                if (delta < 0)
                {
                    throw GpuFatal.Fatal($"An image left a page it was never counted on: page=0x{page:X}.");
                }

                Volatile.Write(ref _liveBlocks[page >> CountLeafBits], new int[1 << (CountLeafBits - CountBlockBits)]);
                Volatile.Write(ref leaf, new int[1 << CountLeafBits]);
            }

            // One writer at a time (the image cache lock), so a page's first and last owner are told apart.
            var owners = Interlocked.Add(ref leaf[page & CountLeafMask], delta);
            if (owners < 0)
            {
                throw GpuFatal.Fatal($"An image left a page it was never counted on: page=0x{page:X}.");
            }

            if (owners == 0 || (delta > 0 && owners == delta))
            {
                Interlocked.Add(ref _liveBlocks[page >> CountLeafBits]![(page & CountLeafMask) >> CountBlockBits], delta > 0 ? 1 : -1);
            }
        }
    }

    /// <summary>
    /// Whether a live image covers any 64 KiB page of the range. Lock free; see the
    /// class comment for why a false answer is as good as a locked lookup.
    /// </summary>
    public bool MayHaveOwners(ulong address, ulong size)
    {
        if (!TryGetPageRange(address, size, out _, out _))
        {
            return false;
        }

        var page = address >> CountPageBits;
        var last = (address + size - 1) >> CountPageBits;
        while (page <= last)
        {
            var leaf = Volatile.Read(ref _liveOwners[page >> CountLeafBits]);
            if (leaf is null)
            {
                // No image has ever been counted anywhere in this leaf.
                page = (page | CountLeafMask) + 1;
                continue;
            }

            // Whole vectors of counts at a time, and for the blocks the range covers whole, one count each: an arena a shader
            // stores to spans thousands of pages, and is asked about for every dispatch that binds it.
            var leafLast = Math.Min(last, page | CountLeafMask);
            const ulong blockMask = (1UL << CountBlockBits) - 1;
            var firstBlock = (page + blockMask) & ~blockMask;
            var endBlock = (leafLast + 1) & ~blockMask;
            if (firstBlock >= endBlock)
            {
                if (AnyOwner(leaf, page, leafLast + 1))
                {
                    return true;
                }
            }
            else
            {
                // The page counts are published before the owner lists, the block counts with them: a range none of whose
                // blocks counts a page has none, as one none of whose pages counts an owner.
                var blocks = Volatile.Read(ref _liveBlocks[page >> CountLeafBits])!;
                var first = (int)((firstBlock & CountLeafMask) >> CountBlockBits);
                if (AnyOwner(leaf, page, firstBlock) || AnyOwner(leaf, endBlock, leafLast + 1) ||
                    blocks.AsSpan(first, (int)((endBlock - firstBlock) >> CountBlockBits)).ContainsAnyExcept(0))
                {
                    return true;
                }
            }

            page = leafLast + 1;
        }

        // The counts were read before anything the caller reads next, as with a volatile read of each.
        Volatile.ReadBarrier();
        return false;
    }

    private static bool AnyOwner(int[] leaf, ulong page, ulong end) =>
        page < end && leaf.AsSpan((int)(page & CountLeafMask), (int)(end - page)).ContainsAnyExcept(0);

    public static bool TryGetPageRange(ulong address, ulong size, out ulong first, out ulong lastExclusive)
    {
        first = 0;
        lastExclusive = 0;
        if (size == 0 || address >= AddressSpaceSize || size > AddressSpaceSize - address)
        {
            return false;
        }

        first = address >> PageBits;
        lastExclusive = ((address + size - 1) >> PageBits) + 1;
        return true;
    }
}
