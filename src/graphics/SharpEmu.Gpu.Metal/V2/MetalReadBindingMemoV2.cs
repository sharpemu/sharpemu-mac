// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The window range a read-only guest-range binding resolved to, kept per range with what makes it stand
/// (MetalRenderHost.ReadBindingMemo.cs, SHARPEMU_METAL_V2_READ_BINDING_MEMO_RANGES). Unlike
/// <see cref="MetalReadBindingMemo"/>, whose entries answer only while nothing anywhere moved (the submission, the window
/// cuts, the image set, any image going GPU-modified), an entry here is checked against its own range: the window
/// object it was placed in is still in the partition with the same buffer, and the caller checks the rest per range.
/// The worker's alone: no locks.
/// </summary>
internal sealed class MetalReadBindingMemoV2
{
    internal const int Ways = MetalReadBindingMemo.Ways;

    private const byte FlagValid = 1;
    private const byte FlagCompute = 2;

    /// <summary>What the image flush over the range was answered by when the entry was stored.</summary>
    internal enum ImageTier : byte
    {
        /// <summary>No image owns a page of the range: the flush returns at its page test. Checked live, or found so since
        /// the last image was added anywhere (<see cref="Entry.ImageSet"/>, here MetalImageCache.OwnerAdditions).</summary>
        NoOwnerPages,

        /// <summary>Owner pages, but no image overlaps the bytes, at image-set version <see cref="Entry.ImageSet"/>.</summary>
        NoImage,

        /// <summary>One or two images overlap the bytes, none GPU-modified, at <see cref="Entry.ImageSet"/>.</summary>
        Held,
    }

    internal struct Entry
    {
        public ulong Address;
        public uint Size;
        public byte Flags;
        public ImageTier Tier;
        public byte HeldImages;
        public ulong Alias;
        public MetalWindowPartition.Window? Window;
        public nint Buffer;
        public ulong Offset;
        public ulong GpuAddress;
        public long ImageSet;
    }

    // Beside each entry: what is read only on some lookups.
    internal struct Side
    {
        // The single-copy trap version the window was checked at.
        public long Trap;

        // The mapping the alias was last resolved under (MetalRenderHost.MappingNow); 0 before the first hit.
        public long Mapping;

        // The submission the entry last answered in (hits_new_cb).
        public ulong Serial;

        // Tier Held: the images over the range.
        public MetalCachedImage? Image0;
        public MetalCachedImage? Image1;
    }

    private readonly int _setMask;
    private readonly Entry[] _entries;
    private readonly Side[] _sides;

    public MetalReadBindingMemoV2(int sets = 0)
    {
        sets = sets == 0 ? MetalReadBindingMemo.DefaultSets : sets;
        _setMask = sets - 1;
        _entries = new Entry[sets * Ways];
        _sides = new Side[sets * Ways];
    }

    public long Hits, Misses, Stores, Verified, Evictions, Released;

    // One per miss, the first check that failed (they add up to Misses).
    public long MissEmpty, MissOtherKey, MissAlias, MissWindowRetired, MissWindowBuffer, MissTrap;
    public long MissImagePages, MissImageSet, MissImageGpuModified, MissStencilPlane, MissHtileWords;
    public long RefusedTrace, RefusedUnmapped, RefusedWindow, RefusedFill, RefusedLabel, RefusedStaged;

    // What hits did: re-checked a moved trap or image-set version for the range, took the window lock to pin and
    // touch the window in this submission, answered in another submission than the last, answered while fills,
    // label copies or staged copies were pending (all of which the v1 memo refused).
    public long RevalidatedTrap, RevalidatedImageSet, WindowTouches, HitsNewCommandBuffer, HitsWithPending;

    // Entries over pages no image owned whose pages were asked again, and those answered because no image was added since.
    public long OwnersAsked, OwnersStand;

    // Lookups whose alias stands because the mapping is the one it was resolved under, and those that resolved it.
    public long MappingAsked, MappingStands;

    // Chains whose answer was not kept: an image flushed, not a window, the window left the partition while the
    // chain ran, a range of 4 GiB or more, more than two images over the range.
    public long StoreSkipFlushed, StoreSkipNotInPlace, StoreSkipRetiredAfter, StoreSkipLarge, StoreSkipImageMany, StoreSkipStencilPlane;

    private static byte FlagsOf(bool compute) => (byte)(FlagValid | (compute ? FlagCompute : 0));

    /// <summary>
    /// Frees an entry that can never answer again (its window left the partition or changed its buffer, the images
    /// over its range changed): left in place it would keep the window and the images it holds alive until its way
    /// was evicted.
    /// </summary>
    public void Release(int index)
    {
        _entries[index] = default;
        _sides[index] = default;
        Released++;
    }

    /// <summary>The entry at an index <see cref="Find"/> or <see cref="Insert"/> returned.</summary>
    public ref Entry At(int index) => ref _entries[index];

    public ref Side SideAt(int index) => ref _sides[index];

    /// <summary>
    /// The index of the range's entry, moved to the front of its set; -1 when the set holds none (the miss is
    /// counted as empty or other_key).
    /// </summary>
    public int Find(ulong address, ulong size, bool compute)
    {
        var first = MetalReadBindingMemo.SetIndex(address, size, compute, _setMask) * Ways;
        var flags = FlagsOf(compute);
        var any = false;
        for (var way = 0; way < Ways; way++)
        {
            ref var entry = ref _entries[first + way];
            if (entry.Flags == flags && entry.Address == address && entry.Size == size)
            {
                if (way != 0)
                {
                    MoveToFront(first, way);
                }

                return first;
            }

            any |= entry.Flags != 0;
        }

        Misses++;
        if (any)
        {
            MissOtherKey++;
        }
        else
        {
            MissEmpty++;
        }

        return -1;
    }

    /// <summary>
    /// The index of a front entry for the range, cleared but for its key: the range's entry if it had one, otherwise
    /// a new one, the set's least recently used entry evicted.
    /// </summary>
    public int Insert(ulong address, uint size, bool compute)
    {
        var first = MetalReadBindingMemo.SetIndex(address, size, compute, _setMask) * Ways;
        var flags = FlagsOf(compute);
        var found = -1;
        for (var way = 0; way < Ways && found < 0; way++)
        {
            ref var entry = ref _entries[first + way];
            if (entry.Flags == flags && entry.Address == address && entry.Size == size)
            {
                found = way;
            }
        }

        // A free way first (never filled, or released), otherwise the set's least recently used entry.
        for (var way = 0; way < Ways && found < 0; way++)
        {
            if (_entries[first + way].Flags == 0)
            {
                found = way;
            }
        }

        if (found < 0)
        {
            Evictions++;
            found = Ways - 1;
        }

        if (found != 0)
        {
            MoveToFront(first, found);
        }

        _entries[first] = new Entry { Address = address, Size = size, Flags = flags };
        _sides[first] = default;
        Stores++;
        return first;
    }

    private void MoveToFront(int first, int way)
    {
        // At most Ways - 1 entries move down one way: element copies, not a bulk move with its write-barrier call.
        var entries = _entries;
        var sides = _sides;
        var entry = entries[first + way];
        var side = sides[first + way];
        for (var index = first + way; index > first; index--)
        {
            entries[index] = entries[index - 1];
            sides[index] = sides[index - 1];
        }

        entries[first] = entry;
        sides[first] = side;
    }

    /// <summary>The counters since the last call (the PERF line's read_binding_memo); resets them.</summary>
    public string TakeCounters()
    {
        var text = $"ranges=1 hits={Hits} misses={Misses} stores={Stores} verified={Verified} evictions={Evictions} released={Released} " +
            $"miss_by=(empty={MissEmpty},other_key={MissOtherKey},alias={MissAlias},window_retired={MissWindowRetired}," +
            $"window_buffer={MissWindowBuffer},trap={MissTrap},image_pages={MissImagePages},image_set={MissImageSet}," +
            $"image_gpu_modified={MissImageGpuModified},stencil_plane={MissStencilPlane},htile_words={MissHtileWords}) " +
            $"refused_by=(trace={RefusedTrace},unmapped={RefusedUnmapped},window={RefusedWindow},fill={RefusedFill}," +
            $"label={RefusedLabel},staged={RefusedStaged}) " +
            $"revalidated=(trap={RevalidatedTrap},image_set={RevalidatedImageSet}) owners=(asked={OwnersAsked},stand={OwnersStand}) " +
            $"mapping=(asked={MappingAsked},stand={MappingStands}) " +
            $"window_touches={WindowTouches} " +
            $"hits_new_cb={HitsNewCommandBuffer} hits_with_pending={HitsWithPending} " +
            $"store_skip=(flushed={StoreSkipFlushed},image_many={StoreSkipImageMany},not_in_place={StoreSkipNotInPlace}," +
            $"retired_after={StoreSkipRetiredAfter},large={StoreSkipLarge},stencil_plane={StoreSkipStencilPlane})";
        Hits = Misses = Stores = Verified = Evictions = Released = 0;
        MissEmpty = MissOtherKey = MissAlias = MissWindowRetired = MissWindowBuffer = MissTrap = 0;
        MissImagePages = MissImageSet = MissImageGpuModified = MissStencilPlane = MissHtileWords = 0;
        RefusedTrace = RefusedUnmapped = RefusedWindow = RefusedFill = RefusedLabel = RefusedStaged = 0;
        RevalidatedTrap = RevalidatedImageSet = WindowTouches = HitsNewCommandBuffer = HitsWithPending = 0;
        OwnersAsked = OwnersStand = 0;
        MappingAsked = MappingStands = 0;
        StoreSkipFlushed = StoreSkipNotInPlace = StoreSkipRetiredAfter = StoreSkipLarge = StoreSkipImageMany = StoreSkipStencilPlane = 0;
        return text;
    }
}
