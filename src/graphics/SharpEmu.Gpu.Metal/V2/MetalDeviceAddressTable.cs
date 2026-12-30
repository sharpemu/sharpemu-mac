// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>Where the device-address table finds the window bytes of a guest run.</summary>
internal interface IMetalGranuleRuns
{
    /// <summary>
    /// The longest run from <paramref name="gpuVa"/>, in whole pages and at most
    /// <paramref name="size"/>, that is contiguous in the backing and inside one granule,
    /// with the backing offset of its first byte; false when its first page is not backed.
    /// </summary>
    bool TryResolveGranuleRun(ulong gpuVa, ulong size, ulong page, out ulong backingOffset, out ulong length, out int granule);

    /// <summary>Changes whenever the windows are cut differently.</summary>
    long PartitionVersion { get; }

    /// <summary>
    /// The guest ranges whose backing may have changed since <paramref name="since"/> (a version an earlier call
    /// returned), and the version now; false when that is unknown, so every run must be resolved again.
    /// </summary>
    bool TryCollectBackingChanges(long since, List<(ulong Address, ulong Size)> changes, out long now)
    {
        changes.Clear();
        now = long.MinValue;
        return false;
    }

    /// <summary>
    /// The window holding a backing offset: its id, the offset it ends at, and the GPU
    /// address of the offset in it.
    /// </summary>
    (int Id, ulong End, ulong GpuAddress) WindowAt(ulong backingOffset);

    /// <summary>The chunk size of the trap map (single-copy chunks); 0 when there is none.</summary>
    ulong TrapChunkBytes => 0;

    /// <summary>How many chunks the trap map has.</summary>
    int TrapChunkCount => 0;

    /// <summary>Changes whenever the trap map does.</summary>
    long TrapVersion => 0;

    /// <summary>
    /// Copies the trap map, one byte per backing chunk (<see cref="TrapChunkCount"/> of them):
    /// nonzero for a chunk whose bytes the windows do not hold - a single-copy hole, or one the
    /// shadow mode would have made - so a device-address access to it is reported. Returns how
    /// many chunks are set.
    /// </summary>
    int CopyTrapChunks(Span<byte> chunks) => 0;
}

/// <summary>
/// The sorted range table a device-address program binary-searches
/// (sharpemu_resolve_device_address in resource_prelude.msl): one entry per run of a mapped
/// guest span that is contiguous in the backing and lies in one granule and one window,
/// giving the GPU address its first page lives at. The shader computes base + (page -
/// firstPage) * pageSize + pageOffset, which is exact because the run is contiguous in the
/// backing as well as in guest space.
///
/// <para>
/// The mapped spans are resolved into backing runs cut at granule edges when the spans
/// change (<see cref="Rebuild"/>), and those are cut again at window edges into the entries
/// whenever the windows are cut differently (<see cref="Recut"/>), which needs no lookup of
/// the guest mappings. An entry in one window is named by naming that window, and an entry
/// in one granule is flagged and learned by the reach set (MetalRenderHost.DeviceAddressReach.cs)
/// one granule at a time. The cuts cost one entry per granule or window edge a run crosses:
/// Demon's Souls in-world maps ~11.2 GiB in ~1750 spans, which made ~2550 entries over 1 GiB
/// windows and makes ~2900 over 32 MiB granules (one more per 32 MiB of span; a window edge
/// moved off a granule edge adds at most one more), against the 16384 the shader's search
/// covers. The per-invocation range cache still hits for every access that stays inside one
/// run, which a granule of 32 MiB leaves almost all of.
/// </para>
///
/// <para>
/// An entry's page count carries the reach flag in its upper half: bit 63 marks a run in a
/// window the submission did not name and bits 32..62 its granule, so the shader can report
/// it; bits 0..31 are the page count (a run is at most one granule).
/// </para>
///
/// <para>
/// Single-copy trap (artifacts/memopt/single-copy-device-address.md, option (a)): runs are
/// also cut at the edges of the chunks the trap map sets (<see cref="IMetalGranuleRuns.CopyTrapChunks"/>),
/// and an entry over such chunks has bit 62 set and its first backing page in bits 32..61
/// instead: the shader counts every access to it and reports the page
/// (MetalDeviceAddressReach). A trap entry is never flagged unnamed: its access does not land
/// (or, in the shadow mode, lands without learning a granule).
/// </para>
/// </summary>
internal sealed class MetalDeviceAddressTable
{
    internal const int EntryBytes = MetalDeviceAddressIndex.EntryBytes;
    internal const ulong UnnamedFlag = 1UL << 63;
    internal const ulong TrapFlag = 1UL << 62;
    internal const int GranuleShift = 32;
    internal const ulong PageCountMask = MetalDeviceAddressIndex.PageCountMask;
    internal const ulong MaxGranule = 0x3FFF_FFFFUL;
    internal const ulong MaxTrapPage = 0x3FFF_FFFFUL;

    // The entries in table order, each with its granule, its window and the first backing page of a trap entry (-1 for the
    // others).
    private sealed class Cut
    {
        public readonly List<(ulong FirstPage, ulong PageCount, ulong Base)> Entries = new();
        public readonly List<int> Granules = new();
        public readonly List<int> Windows = new();
        public readonly List<long> TrapPages = new();

        public int Count => Entries.Count;

        public void Clear()
        {
            Entries.Clear();
            Granules.Clear();
            Windows.Clear();
            TrapPages.Clear();
        }

        public void Add((ulong FirstPage, ulong PageCount, ulong Base) entry, int granule, int window, long trapPage)
        {
            Entries.Add(entry);
            Granules.Add(granule);
            Windows.Add(window);
            TrapPages.Add(trapPage);
        }

        public void AddRange(Cut other, int first, int end)
        {
            Entries.AddRange(CollectionsMarshal.AsSpan(other.Entries)[first..end]);
            Granules.AddRange(CollectionsMarshal.AsSpan(other.Granules)[first..end]);
            Windows.AddRange(CollectionsMarshal.AsSpan(other.Windows)[first..end]);
            TrapPages.AddRange(CollectionsMarshal.AsSpan(other.TrapPages)[first..end]);
        }

        // The first entry at or after `from` whose first page is `page` or higher.
        public int IndexOfPage(ulong page, int from)
        {
            var entries = CollectionsMarshal.AsSpan(Entries);
            int low = from, high = entries.Length;
            while (low < high)
            {
                var middle = (low + high) >> 1;
                if (entries[middle].FirstPage < page)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle;
                }
            }

            return low;
        }
    }

    // The runs in address order. The spare lists take the next set of runs and entries, which are then swapped in.
    private List<(ulong FirstPage, ulong PageCount, ulong Offset, int Granule)> _runs = new();
    private List<(ulong FirstPage, ulong PageCount, ulong Offset, int Granule)> _spareRuns = new();
    private Cut _cut = new();
    private Cut _spareCut = new();
    private byte[] _trapChunks = [];
    private int _trappedChunks;
    private uint[] _index = [];
    private int _maxEntries = (int)Gen5MslTranslator.MaxAddressRangeCount;

    /// <summary>The entries in table order.</summary>
    public IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> Entries => _cut.Entries;

    /// <summary>The granule of each entry, in table order.</summary>
    public ReadOnlySpan<int> EntryGranules => CollectionsMarshal.AsSpan(_cut.Granules);

    /// <summary>The window of each entry, in table order.</summary>
    public ReadOnlySpan<int> EntryWindows => CollectionsMarshal.AsSpan(_cut.Windows);

    /// <summary>Every granule some entry lies in.</summary>
    public MetalWindowSet Granules { get; } = new();

    /// <summary>Every window some entry lies in.</summary>
    public MetalWindowSet Windows { get; } = new();

    /// <summary>The window cut the entries were made for.</summary>
    public long PartitionVersion { get; private set; } = long.MinValue;

    /// <summary>The trap map the entries were made for.</summary>
    public long TrapVersion { get; private set; } = long.MinValue;

    /// <summary>Entries the trap flags, and the bytes they cover.</summary>
    public int TrapEntryCount { get; private set; }

    public ulong TrapBytes { get; private set; }

    /// <summary>Trap pieces left unflagged: a run whose backing is not page-aligned, or a table with no room for the cuts.</summary>
    public int TrapUnflagged { get; private set; }

    /// <summary>Whether the last cut dropped every trap flag because the cuts did not fit the table.</summary>
    public bool TrapOverflowed { get; private set; }

    public int SpanCount { get; private set; }

    /// <summary>Bytes the entries cover.</summary>
    public ulong SpanBytes { get; private set; }

    /// <summary>The backing bytes of every mapped run (an offset and a size): the same bytes twice where they are mapped twice.</summary>
    public void AddBackingRuns(List<(ulong Offset, ulong Size)> runs)
    {
        foreach (var run in CollectionsMarshal.AsSpan(_runs))
        {
            runs.Add((run.Offset, run.PageCount << DeviceAddressPaging.PageBits));
        }
    }

    public int Count => _cut.Count;

    /// <summary>Bytes <see cref="Write"/> needs: the entries, then the granule index.</summary>
    public int ByteSize => Math.Max((_cut.Count * EntryBytes) + (_index.Length * sizeof(uint)), EntryBytes);

    /// <summary>
    /// Rebuilds the entries from the mapped guest spans. Pages with no window are left out,
    /// never copied, because a shader store through a copied page would not reach guest
    /// memory.
    /// </summary>
    /// <remarks>
    /// The spans change whenever the guest maps or unmaps memory, which one title does 5 to 45 times a second, and
    /// resolving and cutting everything again each time (~6900 spans, ~22000 entries, ~2 ms) was an eighth of its GPU worker.
    /// The runs and entries are kept instead, and only the guest pages that changed are done again (<see cref="Update"/>):
    /// those a mapping change since touched (<see cref="IMetalGranuleRuns.TryCollectBackingChanges"/>) and those a span
    /// gained or lost. When the mapping changes are unknown (a change that named no range, a journal that no longer holds
    /// them, a backing without a journal) everything is resolved, as before.
    /// SHARPEMU_METAL_V2_DA_INCREMENTAL=0 resolves everything always; =verify also builds the table whole after every
    /// update and fails when that translates any page otherwise.
    /// </remarks>
    public void Rebuild(IMetalGranuleRuns memory, Action<Action<ulong, ulong>> forEachSpan, int maxEntries)
    {
        // The version is taken before the spans and the backing are read: a change made meanwhile is read now, or is
        // named by the next call, or both.
        var version = long.MinValue;
        var known = Incremental != IncrementalMode.Off &&
            memory.TryCollectBackingChanges(_backingVersion, _backingChanges, out version);
        if (!known)
        {
            // The version to start from next time: a backing without a journal answers MinValue, and stays full.
            memory.TryCollectBackingChanges(long.MinValue, _backingChanges, out version);
        }

        _spareSpans.Clear();
        forEachSpan(_collectSpan ??= (address, size) => _spareSpans.Add((address, address + size)));
        (_spans, _spareSpans) = (_spareSpans, _spans);
        SpanCount = _spans.Count;
        var ordered = InOrder(_spans);
        if (!known || !_spansOrdered || !ordered || maxEntries != _maxEntries)
        {
            _maxEntries = maxEntries;
            ResolveAll(memory);
            Recut(memory);
            Interlocked.Increment(ref _fullRebuilds);
        }
        else
        {
            Update(memory);
            if (Incremental == IncrementalMode.Verify)
            {
                VerifyUpdate(memory, version);
            }
        }

        _spansOrdered = ordered;
        _backingVersion = version;
        Interlocked.Increment(ref _rebuilds);
        Interlocked.Add(ref _spansResolved, SpansResolved);
    }

    internal enum IncrementalMode : byte
    {
        Off,
        On,
        Verify,
    }

    internal static IncrementalMode Incremental { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_INCREMENTAL") switch
        {
            "0" => IncrementalMode.Off,
            "verify" => IncrementalMode.Verify,
            _ => IncrementalMode.On,
        };

    /// <summary>How many spans the last <see cref="Rebuild"/> resolved, whole or in part (the others kept their runs).</summary>
    public int SpansResolved { get; private set; }

    private long _rebuilds;
    private long _fullRebuilds;
    private long _spansResolved;

    /// <summary>The rebuilds since the last take, how many of them resolved everything, and the spans they resolved.</summary>
    public (long Rebuilds, long Full, long SpansResolved) TakeRebuildCounters() =>
        (Interlocked.Exchange(ref _rebuilds, 0), Interlocked.Exchange(ref _fullRebuilds, 0), Interlocked.Exchange(ref _spansResolved, 0));

    // The spans the runs were resolved for, in address order, and the list the next ones are collected in.
    private List<(ulong Start, ulong End)> _spans = [];
    private List<(ulong Start, ulong End)> _spareSpans = [];
    private Action<ulong, ulong>? _collectSpan;
    private bool _spansOrdered;
    private long _backingVersion = long.MinValue;
    private readonly List<(ulong Address, ulong Size)> _backingChanges = [];

    // The changed pages as sorted, disjoint [first, end) intervals that do not touch.
    private readonly List<(ulong First, ulong End)> _dirty = [];

    // The page intervals an update replaced and the new runs in each.
    private readonly List<(ulong FirstPage, ulong EndPage, int FirstRun, int EndRun)> _replaced = [];
    private MetalDeviceAddressTable? _verifier;

    // Whether the spans are sorted and disjoint, as SpanSet keeps them.
    private static bool InOrder(List<(ulong Start, ulong End)> spans)
    {
        var end = 0UL;
        foreach (var span in CollectionsMarshal.AsSpan(spans))
        {
            if (span.Start < end || span.End <= span.Start)
            {
                return false;
            }

            end = span.End;
        }

        return true;
    }

    private void ResolveAll(IMetalGranuleRuns memory)
    {
        _runs.Clear();
        foreach (var (start, end) in CollectionsMarshal.AsSpan(_spans))
        {
            ResolvePages(memory, FirstWholePage(start), EndWholePage(end), _runs);
        }

        if (!InOrder(_spans))
        {
            _runs.Sort(static (left, right) => left.FirstPage.CompareTo(right.FirstPage));
        }

        SpansResolved = _spans.Count;
        SpanBytes = 0;
        foreach (var run in CollectionsMarshal.AsSpan(_runs))
        {
            SpanBytes += run.PageCount << DeviceAddressPaging.PageBits;
        }
    }

    private static ulong FirstWholePage(ulong address) =>
        (address >> DeviceAddressPaging.PageBits) + ((address & (DeviceAddressPaging.PageSize - 1)) != 0 ? 1UL : 0UL);

    private static ulong EndWholePage(ulong address) => address >> DeviceAddressPaging.PageBits;

    // Appends the runs of the backed pages in [page, endPage), which one span holds.
    private void ResolvePages(IMetalGranuleRuns memory, ulong page, ulong endPage,
        List<(ulong FirstPage, ulong PageCount, ulong Offset, int Granule)> runs)
    {
        while (page < endPage)
        {
            if (!memory.TryResolveGranuleRun(page << DeviceAddressPaging.PageBits, (endPage - page) << DeviceAddressPaging.PageBits,
                DeviceAddressPaging.PageSize, out var offset, out var length, out var granule))
            {
                page++;
                continue;
            }

            if (runs.Count >= _maxEntries)
            {
                throw Full(_maxEntries, SpanCount, page);
            }

            var pages = length >> DeviceAddressPaging.PageBits;
            runs.Add((page, pages, offset, granule));
            page += pages;
        }
    }

    /// <summary>
    /// Resolves and cuts again only the pages whose span or backing changed. A run ends where the span ends, where the
    /// backing stops being contiguous or at a granule edge, which depends on nothing but the pages on both sides: so a
    /// changed page can move the ends of the runs that hold or touch it, and no other. Those runs are resolved again whole,
    /// and every other run, with its entries while the windows are cut as they were, is kept. The spans must be sorted and
    /// disjoint with a gap between any two, as SpanSet keeps them (it joins spans that touch).
    /// </summary>
    private void Update(IMetalGranuleRuns memory)
    {
        SpansResolved = 0;
        CollectDirtyPages();
        if (_dirty.Count != 0)
        {
            ReplaceRuns(memory);
        }

        if (PartitionVersion != memory.PartitionVersion || TrapVersion != memory.TrapVersion || _trappedChunks != 0)
        {
            // The windows are cut differently, or chunks of the backing are trapped: every entry is cut again.
            Recut(memory);
        }
        else if (_dirty.Count != 0)
        {
            ReplaceEntries(memory);
        }
    }

    // _dirty: the pages the mapping changes touched and those only one of the old (_spareSpans) and new spans holds.
    private void CollectDirtyPages()
    {
        _dirty.Clear();
        foreach (var (address, size) in CollectionsMarshal.AsSpan(_backingChanges))
        {
            if (size != 0)
            {
                AddDirty(address, address > ulong.MaxValue - size ? ulong.MaxValue : address + size);
            }
        }

        var before = CollectionsMarshal.AsSpan(_spareSpans);
        var after = CollectionsMarshal.AsSpan(_spans);
        int old = 0, now = 0;
        var position = 0UL;
        while (true)
        {
            while (old < before.Length && before[old].End <= position)
            {
                old++;
            }

            while (now < after.Length && after[now].End <= position)
            {
                now++;
            }

            if (old == before.Length && now == after.Length)
            {
                break;
            }

            var (oldStart, oldEnd) = old < before.Length
                ? (Math.Max(before[old].Start, position), before[old].End) : (ulong.MaxValue, ulong.MaxValue);
            var (newStart, newEnd) = now < after.Length
                ? (Math.Max(after[now].Start, position), after[now].End) : (ulong.MaxValue, ulong.MaxValue);
            if (oldStart == newStart)
            {
                position = Math.Min(oldEnd, newEnd);
                continue;
            }

            // Only one of them holds the bytes up to where the other starts or it ends.
            var end = oldStart < newStart ? Math.Min(oldEnd, newStart) : Math.Min(newEnd, oldStart);
            AddDirty(Math.Min(oldStart, newStart), end);
            position = end;
        }

        if (_dirty.Count < 2)
        {
            return;
        }

        _dirty.Sort(static (left, right) => left.First.CompareTo(right.First));
        var dirty = CollectionsMarshal.AsSpan(_dirty);
        var merged = 0;
        for (var index = 1; index < dirty.Length; index++)
        {
            if (dirty[index].First <= dirty[merged].End)
            {
                dirty[merged].End = Math.Max(dirty[merged].End, dirty[index].End);
            }
            else
            {
                dirty[++merged] = dirty[index];
            }
        }

        _dirty.RemoveRange(merged + 1, _dirty.Count - merged - 1);
    }

    // Every page [start, end) touches: a page it holds a part of may have gained or lost being held whole.
    private void AddDirty(ulong start, ulong end) =>
        _dirty.Add((start >> DeviceAddressPaging.PageBits, ((end - 1) >> DeviceAddressPaging.PageBits) + 1));

    private void ReplaceRuns(IMetalGranuleRuns memory)
    {
        var runs = CollectionsMarshal.AsSpan(_runs);
        var spans = CollectionsMarshal.AsSpan(_spans);
        var next = _spareRuns;
        next.Clear();
        _replaced.Clear();
        int kept = 0, span = 0;
        for (var index = 0; index < _dirty.Count; index++)
        {
            var (first, end) = _dirty[index];
            // The first run that holds or touches a changed page; the ones before it stay.
            int low = kept, high = runs.Length;
            while (low < high)
            {
                var middle = (low + high) >> 1;
                if (runs[middle].FirstPage + runs[middle].PageCount < first)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle;
                }
            }

            next.AddRange(runs[kept..low]);
            kept = low;
            if (kept < runs.Length)
            {
                first = Math.Min(first, runs[kept].FirstPage);
            }

            // Every run up to one past the changed pages; the next changed pages too when they touch one of these.
            var last = end;
            while (true)
            {
                while (kept < runs.Length && runs[kept].FirstPage <= end)
                {
                    last = Math.Max(last, runs[kept].FirstPage + runs[kept].PageCount);
                    SpanBytes -= runs[kept].PageCount << DeviceAddressPaging.PageBits;
                    kept++;
                }

                if (index + 1 == _dirty.Count || _dirty[index + 1].First > last)
                {
                    break;
                }

                end = _dirty[++index].End;
                last = Math.Max(last, end);
            }

            var firstRun = next.Count;
            while (span < spans.Length && EndWholePage(spans[span].End) <= first)
            {
                span++;
            }

            for (var at = span; at < spans.Length && FirstWholePage(spans[at].Start) < last; at++)
            {
                ResolvePages(memory, Math.Max(first, FirstWholePage(spans[at].Start)), Math.Min(last, EndWholePage(spans[at].End)), next);
                SpansResolved++;
            }

            for (var run = firstRun; run < next.Count; run++)
            {
                SpanBytes += next[run].PageCount << DeviceAddressPaging.PageBits;
            }

            _replaced.Add((first, last, firstRun, next.Count));
        }

        next.AddRange(runs[kept..]);
        if (next.Count > _maxEntries)
        {
            throw Full(_maxEntries, SpanCount, next[_maxEntries].FirstPage);
        }

        (_runs, _spareRuns) = (next, _runs);
    }

    // The entries of the runs ReplaceRuns kept, and those of the runs it resolved, cut as TryCut cuts them.
    private void ReplaceEntries(IMetalGranuleRuns memory)
    {
        var old = _cut;
        _cut = _spareCut;
        _spareCut = old;
        _cut.Clear();
        var kept = 0;
        foreach (var (firstPage, endPage, firstRun, endRun) in CollectionsMarshal.AsSpan(_replaced))
        {
            var first = old.IndexOfPage(firstPage, kept);
            _cut.AddRange(old, kept, first);
            kept = old.IndexOfPage(endPage, first);
            foreach (ref readonly var run in CollectionsMarshal.AsSpan(_runs)[firstRun..endRun])
            {
                _ = TryCutRun(memory, in run, chunkBytes: 0, throwWhenFull: true);
            }
        }

        _cut.AddRange(old, kept, old.Count);
        if (_cut.Count > _maxEntries)
        {
            throw Full(_maxEntries, SpanCount, _cut.Entries[_maxEntries].FirstPage);
        }

        NoteCut();
    }

    // The entries were cut again: what is derived from them, and the version of what Write writes.
    private void NoteCut()
    {
        Generation++;
        Granules.Clear();
        foreach (var granule in CollectionsMarshal.AsSpan(_cut.Granules))
        {
            Granules.Add(granule);
        }

        Windows.Clear();
        foreach (var window in CollectionsMarshal.AsSpan(_cut.Windows))
        {
            Windows.Add(window);
        }

        _index = MetalDeviceAddressIndex.Build(CollectionsMarshal.AsSpan(_cut.Entries), MetalDeviceAddressIndex.ConfiguredGranules, _index);
    }

    // Builds the table whole and compares what both translate. The guest may change a mapping between the two, so a difference counts only while no change was noted since.
    private void VerifyUpdate(IMetalGranuleRuns memory, long version)
    {
        var fresh = _verifier ??= new MetalDeviceAddressTable();
        fresh._maxEntries = _maxEntries;
        fresh._spans = _spans;
        fresh.SpanCount = SpanCount;
        fresh.ResolveAll(memory);
        fresh.Recut(memory);
        var difference = FirstDifference(_cut, fresh._cut);
        if (difference is null && SpanBytes == fresh.SpanBytes && Granules.SetEquals(fresh.Granules) && Windows.SetEquals(fresh.Windows))
        {
            return;
        }

        var since = new List<(ulong Address, ulong Size)>();
        if (!memory.TryCollectBackingChanges(version, since, out _) || since.Count != 0)
        {
            return;
        }

        throw new InvalidOperationException(
            $"The device-address table kept runs that no longer hold: {difference ?? "the granules or windows differ"} " +
            $"entries={Count}/{fresh.Count} span_bytes=0x{SpanBytes:X}/0x{fresh.SpanBytes:X} spans={SpanCount} changed_pages=[" +
            string.Join(", ", _dirty.Take(8).Select(static range => $"0x{range.First:X}..0x{range.End:X}")) + "].");
    }

    // The first page the two cuts translate differently, as text; null when there is none. How a stretch of pages is cut
    // into entries does not matter as long as each page has the same GPU address, granule, window and trap page.
    private static string? FirstDifference(Cut kept, Cut fresh)
    {
        int left = 0, right = 0;
        ulong leftAt = 0, rightAt = 0;
        while (left < kept.Count && right < fresh.Count)
        {
            var one = kept.Entries[left];
            var other = fresh.Entries[right];
            var page = one.FirstPage + leftAt;
            if (page != other.FirstPage + rightAt ||
                one.Base + (leftAt << DeviceAddressPaging.PageBits) != other.Base + (rightAt << DeviceAddressPaging.PageBits) ||
                kept.Granules[left] != fresh.Granules[right] || kept.Windows[left] != fresh.Windows[right] ||
                TrapPageAt(kept, left, leftAt) != TrapPageAt(fresh, right, rightAt))
            {
                return $"kept={one}+{leftAt} fresh={other}+{rightAt}";
            }

            var pages = Math.Min(one.PageCount - leftAt, other.PageCount - rightAt);
            leftAt += pages;
            rightAt += pages;
            if (leftAt == one.PageCount)
            {
                left++;
                leftAt = 0;
            }

            if (rightAt == other.PageCount)
            {
                right++;
                rightAt = 0;
            }
        }

        return left < kept.Count ? $"kept={kept.Entries[left]} fresh=none"
            : right < fresh.Count ? $"kept=none fresh={fresh.Entries[right]}" : null;
    }

    private static long TrapPageAt(Cut cut, int entry, ulong page) =>
        cut.TrapPages[entry] < 0 ? -1 : cut.TrapPages[entry] + (long)page;

    /// <summary>
    /// Cuts the runs into the entries at the window edges as they are now, with the GPU
    /// address of each in its window.
    /// </summary>
    public void Recut(IMetalGranuleRuns memory)
    {
        PartitionVersion = memory.PartitionVersion;
        TrapVersion = memory.TrapVersion;
        var chunkBytes = memory.TrapChunkBytes;
        var trapped = 0;
        if (chunkBytes != 0)
        {
            if (_trapChunks.Length != memory.TrapChunkCount)
            {
                _trapChunks = new byte[memory.TrapChunkCount];
            }

            trapped = memory.CopyTrapChunks(_trapChunks);
        }

        _trappedChunks = trapped;
        TrapOverflowed = false;
        if (!TryCut(memory, trapped == 0 ? 0 : chunkBytes, throwWhenFull: trapped == 0))
        {
            // The trap cuts do not fit the table: no entry is flagged (the host gives every
            // chunk back when it sees this, MetalRenderHost.UploadDeviceAddressTable).
            TryCut(memory, 0, throwWhenFull: true);
            TrapOverflowed = true;
            TrapUnflagged = trapped;
        }

        NoteCut();
    }

    // The entries for the runs, cut at window edges and, given a chunk size, where the trap
    // map changes. False when the table has no room and the caller asked not to throw.
    private bool TryCut(IMetalGranuleRuns memory, ulong chunkBytes, bool throwWhenFull)
    {
        _cut.Clear();
        TrapEntryCount = 0;
        TrapBytes = 0;
        TrapUnflagged = 0;
        foreach (ref readonly var run in CollectionsMarshal.AsSpan(_runs))
        {
            if (!TryCutRun(memory, in run, chunkBytes, throwWhenFull))
            {
                return false;
            }
        }

        return true;
    }

    // Adds the entries of one run.
    private bool TryCutRun(IMetalGranuleRuns memory, in (ulong FirstPage, ulong PageCount, ulong Offset, int Granule) run,
        ulong chunkBytes, bool throwWhenFull)
    {
        const int pageBits = DeviceAddressPaging.PageBits;
        var granule = run.Granule;
        var page = run.FirstPage;
        var left = run.PageCount;
        var at = run.Offset;
        while (left != 0)
        {
            var (window, end, gpuAddress) = memory.WindowAt(at);
            // Window edges are page-aligned; a run that is not keeps its pages whole.
            var pages = Math.Max(1UL, Math.Min(left, (end - at) >> pageBits));
            var pieceEnd = at + (pages << pageBits);
            if (chunkBytes == 0 || !AnyTrapped(at, pieceEnd, chunkBytes))
            {
                if (!TryAdd(page, pages, gpuAddress, granule, window, -1, throwWhenFull))
                {
                    return false;
                }
            }
            else if (at % DeviceAddressPaging.PageSize != 0)
            {
                // Backing that is not page-aligned cannot put a chunk edge between whole
                // pages: the piece stays unflagged.
                TrapUnflagged++;
                if (!TryAdd(page, pages, gpuAddress, granule, window, -1, throwWhenFull))
                {
                    return false;
                }
            }
            else
            {
                for (var cursor = at; cursor < pieceEnd;)
                {
                    var chunk = cursor / chunkBytes;
                    var trap = IsTrapped(chunk);
                    var next = Math.Min(pieceEnd, (chunk + 1) * chunkBytes);
                    while (next < pieceEnd && IsTrapped(next / chunkBytes) == trap)
                    {
                        next = Math.Min(pieceEnd, next + chunkBytes);
                    }

                    var trapPage = trap ? (long)(cursor >> pageBits) : -1;
                    if (trapPage > (long)MaxTrapPage)
                    {
                        TrapUnflagged++;
                        trapPage = -1;
                    }

                    var subPage = page + ((cursor - at) >> pageBits);
                    if (!TryAdd(subPage, (next - cursor) >> pageBits, gpuAddress + (cursor - at), granule, window, trapPage, throwWhenFull))
                    {
                        return false;
                    }

                    cursor = next;
                }
            }

            page += pages;
            at += pages << pageBits;
            left -= pages;
        }

        return true;
    }

    private bool IsTrapped(ulong chunk) => chunk < (ulong)_trapChunks.Length && _trapChunks[chunk] != 0;

    // Whether a chunk overlapping backing bytes [start, end) is trapped.
    private bool AnyTrapped(ulong start, ulong end, ulong chunkBytes)
    {
        var first = start / chunkBytes;
        if (first >= (ulong)_trapChunks.Length)
        {
            return false;
        }

        var last = Math.Min((end - 1) / chunkBytes, (ulong)_trapChunks.Length - 1);
        return _trapChunks.AsSpan((int)first, (int)(last - first + 1)).IndexOfAnyExcept((byte)0) >= 0;
    }

    private bool TryAdd(ulong page, ulong pages, ulong gpuAddress, int granule, int window, long trapPage, bool throwWhenFull)
    {
        if (_cut.Count >= _maxEntries)
        {
            if (throwWhenFull)
            {
                throw Full(_maxEntries, SpanCount, page);
            }

            return false;
        }

        _cut.Add((page, pages, gpuAddress), granule, window, trapPage);
        if (trapPage >= 0)
        {
            TrapEntryCount++;
            TrapBytes += pages << DeviceAddressPaging.PageBits;
        }

        return true;
    }

    /// <summary>Adds the windows of the entries that lie in <paramref name="granules"/> to <paramref name="windows"/>.</summary>
    public void AddWindowsOfGranules(MetalWindowSet granules, MetalWindowSet windows)
    {
        var entryGranules = EntryGranules;
        var entryWindows = EntryWindows;
        for (var index = 0; index < entryGranules.Length; index++)
        {
            if (granules.Contains(entryGranules[index]))
            {
                windows.Add(entryWindows[index]);
            }
        }
    }

    /// <summary>
    /// Adds to <paramref name="granules"/> the granule of every entry that overlaps the guest
    /// range [<paramref name="address"/>, <paramref name="address"/> + <paramref name="size"/>):
    /// the granules a lookup of an address in it may land in. Entries are sorted by first page.
    /// </summary>
    public void AddGranulesOverlapping(ulong address, ulong size, MetalWindowSet granules)
    {
        var entries = CollectionsMarshal.AsSpan(_cut.Entries);
        if (size == 0 || entries.Length == 0)
        {
            return;
        }

        var firstPage = address >> DeviceAddressPaging.PageBits;
        var endPage = ((address + size - 1) >> DeviceAddressPaging.PageBits) + 1;
        // The last entry starting at or before the first page may still cover it.
        int low = 0, high = entries.Length - 1, start = 0;
        while (low <= high)
        {
            var middle = (low + high) >> 1;
            if (entries[middle].FirstPage <= firstPage)
            {
                start = middle;
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        for (var index = start; index < entries.Length; index++)
        {
            var (page, pages, _) = entries[index];
            if (page >= endPage)
            {
                break;
            }

            if (page + (pages & PageCountMask) > firstPage)
            {
                granules.Add(_cut.Granules[index]);
            }
        }
    }

    /// <summary>
    /// Writes the table and its granule index. An entry in a window outside
    /// <paramref name="namedWindows"/> is flagged with its granule; null flags none.
    /// </summary>
    /// <summary>
    /// Moves whenever <see cref="Write"/> could write other bytes for the same named windows: the entries, their trap
    /// pages and the granule index change only in <see cref="Recut"/> and in a <see cref="Rebuild"/> that found changed
    /// pages.
    /// </summary>
    public long Generation { get; private set; }

    public void Write(Span<byte> span, MetalWindowSet? namedWindows)
    {
        span.Clear();
        WriteEntries(span, namedWindows);
        MemoryMarshal.AsBytes(_index.AsSpan()).CopyTo(span[(_cut.Count * EntryBytes)..]);
    }

    /// <summary>The bytes <see cref="WriteFine"/> writes for an index of at most this many granules.</summary>
    public int FineByteSize(int granules) => Math.Max(
        (_cut.Count * EntryBytes) + (MetalDeviceAddressIndex.Words(CollectionsMarshal.AsSpan(_cut.Entries), granules) * sizeof(uint)), EntryBytes);

    /// <summary>Writes the table with an index of at most <paramref name="granules"/> granules, built in place.</summary>
    public void WriteFine(Span<byte> span, MetalWindowSet? namedWindows, int granules)
    {
        if (_cut.Count == 0)
        {
            span.Clear();
            return;
        }

        WriteEntries(span, namedWindows);
        MetalDeviceAddressIndex.Fill(
            CollectionsMarshal.AsSpan(_cut.Entries), granules, MemoryMarshal.Cast<byte, uint>(span[(_cut.Count * EntryBytes)..]));
    }

    private void WriteEntries(Span<byte> span, MetalWindowSet? namedWindows)
    {
        var entries = CollectionsMarshal.AsSpan(_cut.Entries);
        var windows = EntryWindows;
        var granules = EntryGranules;
        var trapPages = EntryTrapPages;
        for (var index = 0; index < entries.Length; index++)
        {
            var (firstPage, pageCount, address) = entries[index];
            var entry = span[(index * EntryBytes)..];
            var named = namedWindows is null || namedWindows.Contains(windows[index]);
            var trapPage = trapPages[index];
            BinaryPrimitives.WriteUInt64LittleEndian(entry, firstPage);
            BinaryPrimitives.WriteUInt64LittleEndian(entry[8..],
                trapPage >= 0 ? Trapped(pageCount, (ulong)trapPage) : named ? pageCount : Flagged(pageCount, granules[index]));
            BinaryPrimitives.WriteUInt64LittleEndian(entry[16..], address);
        }
    }

    /// <summary>The page count an entry carries: flagged with its granule when that is not named.</summary>
    internal static ulong FlaggedPageCount(ulong pageCount, int granule, MetalWindowSet? named) =>
        named is null || granule < 0 || named.Contains(granule) ? pageCount : Flagged(pageCount, granule);

    private static ulong Flagged(ulong pageCount, int granule) =>
        (pageCount & PageCountMask) | UnnamedFlag | (((ulong)granule & MaxGranule) << GranuleShift);

    /// <summary>The page count of a trap entry whose first page is backing page <paramref name="backingPage"/>.</summary>
    internal static ulong Trapped(ulong pageCount, ulong backingPage) =>
        (pageCount & PageCountMask) | TrapFlag | ((backingPage & MaxTrapPage) << GranuleShift);

    /// <summary>The first backing page of each entry the trap flags, -1 for the others, in table order.</summary>
    public ReadOnlySpan<long> EntryTrapPages => CollectionsMarshal.AsSpan(_cut.TrapPages);

    /// <summary>
    /// Adds one run to a table. A span the table has no room for resolves to null in every
    /// shader, so its loads read zero and its stores are dropped without a word; a full
    /// table therefore ends the run instead of truncating.
    /// </summary>
    internal static void AddEntry(
        List<(ulong FirstPage, ulong PageCount, ulong Base)> entries,
        (ulong FirstPage, ulong PageCount, ulong Base) entry,
        int spanCount,
        int maxEntries = (int)Gen5MslTranslator.MaxAddressRangeCount)
    {
        if (entries.Count >= maxEntries)
        {
            throw Full(maxEntries, spanCount, entry.FirstPage);
        }

        entries.Add(entry);
    }

    private static Exception Full(int maxEntries, int spanCount, ulong firstPage) =>
        GpuFatal.Fatal(
            $"The device-address table is full and later guest spans are not addressable: " +
            $"limit={maxEntries} spans_so_far={spanCount} page=0x{firstPage:X}.");
}

/// <summary>
/// The bytes a device-address table last wrote, for the next submission's upload: a copy of them while the table's
/// entries (<see cref="MetalDeviceAddressTable.Generation"/>) and the named windows that flag them are the same, since
/// <see cref="MetalDeviceAddressTable.Write"/> would write the same bytes; a write (kept for the next one) otherwise.
/// </summary>
internal sealed class MetalDeviceAddressTableMemo
{
    private byte[] _bytes = [];
    private int _length = -1;
    private long _generation = -1;
    private bool _flagged;
    private readonly MetalWindowSet _named = new();
    private long _writes;
    private long _copies;

    public long Writes => Interlocked.Read(ref _writes);

    public long Copies => Interlocked.Read(ref _copies);

    public long TakeWrites() => Interlocked.Exchange(ref _writes, 0);

    public long TakeCopies() => Interlocked.Exchange(ref _copies, 0);

    public void Write(MetalDeviceAddressTable table, Span<byte> span, MetalWindowSet? namedWindows, bool memo = true)
    {
        if (memo && _length == span.Length && _generation == table.Generation && _flagged == (namedWindows is not null) &&
            (namedWindows is null || namedWindows.SetEquals(_named)))
        {
            _bytes.AsSpan(0, span.Length).CopyTo(span);
            Interlocked.Increment(ref _copies);
            return;
        }

        table.Write(span, namedWindows);
        Interlocked.Increment(ref _writes);
        if (!memo)
        {
            _length = -1;
            return;
        }

        if (_bytes.Length < span.Length)
        {
            // With room to grow: a title that maps memory all along has the table a little larger every time.
            _bytes = GC.AllocateUninitializedArray<byte>(span.Length + (span.Length / 4));
        }

        span.CopyTo(_bytes);
        _length = span.Length;
        _generation = table.Generation;
        _flagged = namedWindows is not null;
        if (namedWindows is not null)
        {
            _named.CopyFrom(namedWindows);
        }
    }
}
