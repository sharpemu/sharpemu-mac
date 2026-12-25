// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Collections.Frozen;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Guest addresses from <paramref name="Start"/> up to but not including <paramref name="End"/>.</summary>
public readonly record struct GuestRange(ulong Start, ulong End)
{
    public bool Contains(ulong address) => address >= Start && address < End;
}

/// <summary>The translations of one guest address space. All its threads share them, each through its own <see cref="GuestRunner"/>.</summary>
/// <remarks>
/// <para>Any thread may translate, and does so without a lock. Two that need the same code at the same time both do
/// the work, and the second result is thrown away.</para>
/// <para>Nothing here waits for a thread that is inside translated code. That is why code memory is never reused:
/// a translation that <see cref="Invalidate"/> drops stays where it is, and whoever still gets to one of its joints
/// is sent back to the runner.</para>
/// </remarks>
public sealed unsafe partial class GuestCode : IDisposable
{
    /// <summary>The dispatch table has sets of 4 entries, 64 bytes, each a guest and a host address.</summary>
    internal const int TableWays = 4;
    internal const int TableSets = 1 << 15;
    private const int TableHashShift = 15;
    private const nuint DefaultBytes = 1 << 30;

    /// <summary>How <see cref="_regionsOnPage"/> counts. Any size would do.</summary>
    private const int PageShift = 14;

    /// <summary>How many crossed boundaries are worth a new translation of a region. See <see cref="DetourAround"/>.</summary>
    internal const int MaxCrossings = 16;

    private readonly GuestCodeReader _reader;
    private readonly MemoryOrdering _ordering;
    private readonly GuestRange _stops;
    private readonly HostCodeMemory _memory;
    private readonly GuestDecoder _decoder;
    private readonly void* _tableMemory;
    private readonly ulong* _table;

    /// <summary>Guards everything below, and changes to the code memory and the table. Taken last, and only for short.</summary>
    private readonly Lock _gate = new();
    private readonly Dictionary<ulong, nint> _entries = [];

    /// <summary>
    /// Where the regions in use can be entered, many more places than anyone needs. One becomes one of the
    /// <see cref="_entries"/> once someone does; see <see cref="EntryAt"/>. Translators read it without the gate.
    /// </summary>
    private readonly AddressSet _joints = new();

    /// <summary>The branches to a guest address in all regions, whether it has a translation or not.</summary>
    private readonly Dictionary<ulong, List<Link>> _links = [];

    /// <summary>By ascending address in the code memory, detours included.</summary>
    private readonly List<Region> _regions = [];

    /// <summary>The detours, by the access each stands for. See <see cref="DetourAround"/>.</summary>
    private readonly Dictionary<nint, nint> _detours = [];
    private readonly List<CodePatch> _patches = [];

    /// <summary>The regions that stand for code on a page of guest memory, without most of those that were dropped.</summary>
    private readonly Dictionary<ulong, List<Region>> _regionsOnPage = [];
    private FrozenSet<ulong> _functions = FrozenSet<ulong>.Empty;
    private uint _changes;
    private uint _nextWay;
    private long _crossings;
    private int _droppedForChanges;
    private int _droppedForNotes;
    private int _droppedForCrossings;

    private readonly ConcurrentBag<RegionTranslator> _translators = [];

    /// <summary>The instructions for managed code that follow each other, by the address of the first.</summary>
    private readonly ConcurrentDictionary<ulong, Instruction[]> _managedRuns = [];

    /// <summary>Changed under the gate.</summary>
    private readonly SiteNotes _notes = new();
    private bool _disposed;
    private long _translations;
    private long _instructions;
    private long _ticks;
    private long _longestTicks;
    private long _allocated;

    /// <param name="reader">Reads guest code. Called on any thread.</param>
    /// <param name="ordering">How to keep the x86 memory order.</param>
    /// <param name="stops">Addresses that stand for the host, where no guest code can be: reaching one ends <see cref="GuestRunner.Run"/>.</param>
    /// <param name="moved">Guest memory that is not where its addresses say.</param>
    public GuestCode(GuestCodeReader reader, MemoryOrdering ordering, GuestRange stops, MovedRange moved = default)
        : this(reader, ordering, stops, moved, DefaultBytes, true)
    {
    }

    /// <param name="reader">Reads guest code.</param>
    /// <param name="ordering">How to keep the x86 memory order.</param>
    /// <param name="stops">Addresses that are never translated.</param>
    /// <param name="moved">Guest memory that is not where its addresses say.</param>
    /// <param name="bytes">How much translated code there can ever be.</param>
    /// <param name="allowAlternateFloat">False makes a CPU with FEAT_AFP run the code for one without it.</param>
    internal GuestCode(GuestCodeReader reader, MemoryOrdering ordering, GuestRange stops, MovedRange moved, nuint bytes,
        bool allowAlternateFloat)
    {
        _reader = reader;
        _ordering = ordering;
        _stops = stops;
        Moved = moved;
        _decoder = new GuestDecoder(reader, _stops);
        _memory = new HostCodeMemory(bytes);
        var probe = (delegate* unmanaged<ulong, ulong>)_memory.Commit(BuildFloatProbe());
        AlternateFloat = allowAlternateFloat && probe(GuestState.AlternateFloat) == GuestState.AlternateFloat;
        EnterStub = _memory.Commit(BuildEnter());
        ExitStub = _memory.Commit(BuildExit());
        DispatchStub = _memory.Commit(BuildDispatch());
        ReturnMissStub = _memory.Commit(BuildReturnMiss());

        // Empty entries are zero, which is right for every set but the one that guest address 0 belongs to.
        // Zeroed memory costs nothing until it is used, but comes with less alignment than a set needs.
        _tableMemory = NativeMemory.AllocZeroed((TableSets * TableWays * 16) + 64);
        _table = (ulong*)(((nuint)_tableMemory + 63) & ~(nuint)63);
        for (var way = 0; way < TableWays; way++)
        {
            _table[way * 2] = EmptyKey(0);
        }
    }

    /// <summary>
    /// Whether the CPU follows the x86 floating-point rules by itself (FEAT_AFP). Without it,
    /// the sign and payload of NaN results can differ from x86.
    /// </summary>
    public bool AlternateFloat { get; }

    /// <summary>Guest memory that is not where its addresses say. Empty unless the constructor was given one.</summary>
    public MovedRange Moved { get; }

    /// <summary>How many instructions have met <see cref="Moved"/> without having looked where it is. The rest of their code looks since.</summary>
    public int MovedSiteCount => _notes.CountOf(SiteNeed.LookUp);

    /// <summary>How many instructions order their accesses with barriers because one crossed a 16-byte boundary.</summary>
    public int SplitSiteCount => _notes.CountOf(SiteNeed.Barriers);

    /// <summary>How often a thread took a detour because of that.</summary>
    public long CrossingCount => Volatile.Read(ref _crossings);

    /// <summary>How many guest addresses have code that can be entered.</summary>
    public int EntryCount => _entries.Count;

    /// <summary>How many pieces of code were ever translated.</summary>
    public int RegionCount => _regions.Count - _detours.Count;

    /// <summary>What translating has cost so far, over all threads.</summary>
    public TranslationCost Cost => new(Interlocked.Read(ref _translations), Interlocked.Read(ref _instructions),
        TimeSpan.FromTicks(Interlocked.Read(ref _ticks)), TimeSpan.FromTicks(Interlocked.Read(ref _longestTicks)),
        Interlocked.Read(ref _allocated));

    /// <summary>The size of all translated code, dropped code included.</summary>
    public nuint CodeBytes => _memory.BytesUsed;

    /// <summary>What the translated code consists of: how much of it was dropped and why, and what takes the most room.</summary>
    /// <param name="places">How many pieces of guest code to name, by the address they start at.</param>
    public string DescribeUse(int places)
    {
        lock (_gate)
        {
            var (live, dropped) = (0L, 0L);
            var byStart = new Dictionary<ulong, (int Count, long Bytes)>();
            foreach (var region in _regions)
            {
                var bytes = (long)(region.End - region.Start);
                if (region.IsStale)
                {
                    dropped += bytes;
                }
                else
                {
                    live += bytes;
                }

                if (region.Spans.Length != 0)
                {
                    var seen = byStart.GetValueOrDefault(region.Spans[0].Start);
                    byStart[region.Spans[0].Start] = (seen.Count + 1, seen.Bytes + bytes);
                }
            }

            var largest = byStart.OrderByDescending(static place => place.Value.Bytes).Take(places)
                .Select(static place => $"0x{place.Key:X}:{place.Value.Count}x={place.Value.Bytes >> 10}k");
            return $"live_mb={live >> 20} dropped_mb={dropped >> 20} dropped_for=[changes:{_droppedForChanges},notes:{_droppedForNotes}," +
                $"crossings:{_droppedForCrossings}] starts={byStart.Count} detours={_detours.Count} largest=[{string.Join(',', largest)}]";
        }
    }

    internal nint EnterStub { get; }

    internal nint ExitStub { get; }

    internal nint DispatchStub { get; }

    internal nint ReturnMissStub { get; }

    internal HostCodeMemory Memory => _memory;

    internal ulong Table => (ulong)_table;

    internal bool IsStop(ulong address) => _stops.Contains(address);

    /// <summary>
    /// Translates functions before anything runs them. Knowing where functions start also keeps a region from
    /// continuing into the next one, so this is best called before the first <see cref="GuestRunner.Run"/>.
    /// It may also go on while guest threads run.
    /// </summary>
    /// <param name="functions">The addresses of functions. Those without readable code are left out.</param>
    /// <param name="threads">How many threads to use.</param>
    /// <param name="cancellation">Stops early with the usual exception. What has been translated by then stays.</param>
    public void Prepare(IReadOnlyCollection<ulong> functions, int threads, CancellationToken cancellation = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_gate)
        {
            _functions = _functions.Concat(functions).ToFrozenSet();
        }

        Parallel.ForEach(functions, new ParallelOptions { MaxDegreeOfParallelism = threads, CancellationToken = cancellation },
            function => Find(function, false));
    }

    /// <summary>
    /// Drops the translations of guest code that was changed or unmapped. Call it after the change, and before
    /// the addresses are used for something else.
    /// </summary>
    /// <remarks>
    /// As on x86, a thread that is running the old code may go on with it for a while: at most until it next
    /// returns, calls, jumps or executes cpuid.
    /// </remarks>
    public void Invalidate(ulong address, ulong length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (length == 0)
        {
            return;
        }

        var last = address + (length - 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(last, address, nameof(length));
        lock (_gate)
        {
            // Whoever is translating right now may have read the old code.
            _changes++;
            var (firstPage, lastPage) = (address >> PageShift, last >> PageShift);
            if (lastPage - firstPage < (ulong)_regionsOnPage.Count)
            {
                for (var page = firstPage; page <= lastPage; page++)
                {
                    DropOnPage(page, address, last);
                }
            }
            else
            {
                foreach (var page in _regionsOnPage.Keys.Where(page => page >= firstPage && page <= lastPage).ToArray())
                {
                    DropOnPage(page, address, last);
                }
            }

            ApplyPatches();
            foreach (var (start, run) in _managedRuns)
            {
                if (start <= last && run[^1].NextIP > address)
                {
                    _managedRuns.TryRemove(start, out _);
                }
            }
        }
    }

    /// <summary>
    /// Gives an instruction something it turned out to need from now on. False means that the translation at
    /// <paramref name="host"/> already had it, so that running it again would not help.
    /// </summary>
    internal bool Note(ulong guest, SiteNeed need, nint host)
    {
        lock (_gate)
        {
            var region = host == 0 ? null : RegionAt(host);
            region = region?.Origin ?? region;
            if (region is null)
            {
                return false;
            }

            var number = _notes.Add(guest, need);
            if (region.IsStale)
            {
                return true;
            }

            if (region.NotesSeen >= number)
            {
                return false;
            }

            Drop(region);
            _droppedForNotes++;
            ApplyPatches();
            return true;
        }
    }

    /// <summary>
    /// Code that makes the access at <paramref name="site"/> with a barrier and goes on behind it, for a thread that
    /// could not make it as it is because it crosses a 16-byte boundary. 0 means that this is another kind of access, or
    /// that no detour is in reach: <see cref="Note"/> then has the region translated again.
    /// </summary>
    /// <param name="site">The host instruction that makes the access.</param>
    /// <param name="hasNewer">
    /// Whether the region is no longer used, maybe because it has just had enough of these. Its next translation makes
    /// the access without a fault in all the places known by now, so the thread should leave this one. It cannot do that
    /// here: a store in several parts may have made some of them, and must not make them twice.
    /// </param>
    /// <remarks>
    /// Some games have thousands of instructions that cross a boundary now and then, most of them rarely, and a new
    /// translation costs as much as several of these faults.
    /// </remarks>
    internal nint DetourAround(nint site, out bool hasNewer)
    {
        hasNewer = false;
        lock (_gate)
        {
            if (RegionAt(site) is not { } region)
            {
                return 0;
            }

            if (!_detours.TryGetValue(site, out var detour))
            {
                detour = _memory.NextAddress;
                var last = detour + (2 * sizeof(uint));
                if (!HostCodeMemory.CanReach(last, site + sizeof(uint)) || !Arm64Emitter.TryWithBarrier(*(uint*)site, out var first, out var second))
                {
                    return 0;
                }

                var guest = GuestAddressOf(site);
                _memory.Commit([first, second, HostCodeMemory.Branch(Arm64Emitter.BranchWord, last, site + sizeof(uint))]);
                _regions.Add(new Region(detour, last + sizeof(uint), SiteMap.Encode([new GuestSite(0, guest)]), [], 0, 0) { Origin = region });
                _detours[site] = detour;
                _notes.Add(guest, SiteNeed.Barriers);
            }

            _crossings++;
            if (!region.IsStale && ++region.Crossings > MaxCrossings)
            {
                Drop(region);
                _droppedForCrossings++;
                ApplyPatches();
            }

            hasNewer = region.IsStale;
            return detour;
        }
    }

    /// <summary>
    /// The translation of a guest address, made now if there is none. 0 means that there is no readable code.
    /// </summary>
    /// <param name="guest">The guest address.</param>
    /// <param name="missed">Whether translated code looked for it in the dispatch table, which it is then added to.</param>
    internal nint Find(ulong guest, bool missed)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        TranslatedRegion? region = null;
        var changes = 0u;
        while (true)
        {
            FrozenSet<ulong> functions;
            lock (_gate)
            {
                var host = EntryAt(guest);
                if (host == 0 && region is not null && changes == _changes)
                {
                    Add(region);
                    host = _entries[guest];
                }

                ApplyPatches();

                if (host != 0)
                {
                    if (missed)
                    {
                        Remember(guest, host);
                    }

                    return host;
                }

                changes = _changes;
                functions = _functions;
            }

            if (!_translators.TryTake(out var translator))
            {
                translator = NewTranslator();
            }

            var started = Stopwatch.GetTimestamp();
            var allocated = GC.GetAllocatedBytesForCurrentThread();
            region = translator.Translate(guest, functions);
            CountTranslation(translator.InstructionCount, Stopwatch.GetElapsedTime(started).Ticks,
                GC.GetAllocatedBytesForCurrentThread() - allocated);
            _translators.Add(translator);
            if (region is null)
            {
                return 0;
            }
        }
    }

    private void CountTranslation(int instructions, long ticks, long allocated)
    {
        Interlocked.Increment(ref _translations);
        Interlocked.Add(ref _instructions, instructions);
        Interlocked.Add(ref _ticks, ticks);
        Interlocked.Add(ref _allocated, allocated);
        for (var longest = Interlocked.Read(ref _longestTicks); ticks > longest;)
        {
            var seen = Interlocked.CompareExchange(ref _longestTicks, ticks, longest);
            if (seen == longest)
            {
                break;
            }

            longest = seen;
        }
    }

    /// <summary>The instruction for managed code at an address and those that follow without a gap.</summary>
    internal Instruction[] ManagedRunAt(ulong address)
    {
        if (_managedRuns.TryGetValue(address, out var run))
        {
            return run;
        }

        var changes = Volatile.Read(ref _changes);
        run = _decoder.ManagedRunAt(address);
        lock (_gate)
        {
            if (changes == _changes)
            {
                _managedRuns[address] = run;
            }
        }

        return run;
    }

    /// <summary>Decodes the instruction translated code just stopped at.</summary>
    internal Instruction InstructionAt(ulong address) => _decoder.InstructionAt(address);

    /// <summary>The guest instruction that the host instruction at <paramref name="host"/> belongs to.</summary>
    internal ulong GuestAddressOf(nint host) => TryGetGuestAddress(host, out var guest)
        ? guest
        : throw new InvalidOperationException($"0x{host:X} is not the translation of anything.");

    /// <summary>The same for an address that may be anywhere.</summary>
    internal bool TryGetGuestAddress(nint host, out ulong guest)
    {
        guest = 0;
        if (host < _memory.Start || host >= _memory.End)
        {
            return false;
        }

        Region? region;
        lock (_gate)
        {
            region = RegionAt(host);
        }

        if (region is null)
        {
            return false;
        }

        guest = SiteMap.Find(region.Sites, (int)((host - region.Start) / sizeof(uint)));
        return true;
    }

    private Region? RegionAt(nint host)
    {
        Region? region = null;
        var (low, high) = (0, _regions.Count);
        while (low < high)
        {
            var middle = (low + high) / 2;
            if (_regions[middle].Start <= host)
            {
                region = _regions[middle];
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return region is not null && host < region.End ? region : null;
    }

    private void DropOnPage(ulong page, ulong first, ulong last)
    {
        if (!_regionsOnPage.TryGetValue(page, out var regions))
        {
            return;
        }

        foreach (var region in regions)
        {
            if (!region.IsStale && region.Covers(first, last))
            {
                Drop(region);
                _droppedForChanges++;
            }
        }

        regions.RemoveAll(static region => region.IsStale);
        if (regions.Count == 0)
        {
            _regionsOnPage.Remove(page);
        }
    }

    /// <summary>Sends everyone who gets to one of a region's joints back to the runner. <see cref="ApplyPatches"/> has to follow.</summary>
    private void Drop(Region region)
    {
        region.IsStale = true;
        foreach (var (word, guest) in SiteMap.Decode(region.Sites))
        {
            var host = region.Start + (word * sizeof(uint));
            if (!IsJoint(host))
            {
                continue;
            }

            _joints.Remove(guest);
            _patches.Add(new CodePatch(host, HostCodeMemory.Branch(BranchWithLink, host, region.Start + (region.StaleWord * sizeof(uint)))));
            if (_entries.TryGetValue(guest, out var current) && current == host)
            {
                Forget(guest);
            }
        }
    }

    private const uint BranchWithLink = 0x9400_0000;

    private RegionTranslator NewTranslator() => new(_reader, _ordering, _stops, AlternateFloat, Moved, _notes, _joints);

    /// <summary>
    /// Whether a region that is in use can be entered at the first host instruction of a guest instruction: only there
    /// is it a nop. A guest instruction that needs no code shares the one behind it, which is as good.
    /// </summary>
    private static bool IsJoint(nint host) => *(uint*)host == Arm64Emitter.NopWord;

    /// <summary>
    /// Where the translation of a guest address can be entered, 0 if there is none. <see cref="ApplyPatches"/> has to
    /// follow, because this may be the first time that anyone enters it there.
    /// </summary>
    private nint EntryAt(ulong guest)
    {
        if (_entries.TryGetValue(guest, out var host) || !_joints.Contains(guest))
        {
            return host;
        }

        foreach (var region in _regionsOnPage.GetValueOrDefault(guest >> PageShift, []))
        {
            if (region.IsStale || !region.Covers(guest, guest) || !SiteMap.TryFind(region.Sites, guest, out var word))
            {
                continue;
            }

            host = region.Start + (word * sizeof(uint));
            if (IsJoint(host))
            {
                _entries[guest] = host;
                PatchLinks(guest, host);
                return host;
            }
        }

        return 0;
    }

    /// <summary>Makes a region executable and connects it with the others in both directions.</summary>
    private void Add(TranslatedRegion region)
    {
        var start = _memory.NextAddress;
        foreach (var link in region.Links)
        {
            var site = start + (link.Word * sizeof(uint));
            var target = EntryAt(link.Target);
            if (target != 0 && HostCodeMemory.CanReach(site, target))
            {
                region.Code[link.Word] = HostCodeMemory.Branch(region.Code[link.Word], site, target);
            }
        }

        _memory.Commit(region.Code);
        var added = new Region(start, start + (region.Code.Length * sizeof(uint)), region.Sites, region.Spans,
            region.StaleWord, region.NotesSeen);
        _regions.Add(added);
        foreach (var (word, guest) in SiteMap.Decode(region.Sites))
        {
            if (IsJoint(start + (word * sizeof(uint))))
            {
                _joints.Add(guest);
            }
        }

        var next = 0ul;
        foreach (var (first, end) in region.Spans)
        {
            for (var page = Math.Max(first >> PageShift, next); page <= (end - 1) >> PageShift; page++)
            {
                (_regionsOnPage.TryGetValue(page, out var regions) ? regions : _regionsOnPage[page] = []).Add(added);
                next = page + 1;
            }
        }

        foreach (var link in region.Links)
        {
            if (!_stops.Contains(link.Target))
            {
                (_links.TryGetValue(link.Target, out var sites) ? sites : _links[link.Target] = [])
                    .Add(new Link(start + (link.Word * sizeof(uint)), start + (link.StubWord * sizeof(uint))));
            }
        }

        foreach (var (guest, word) in region.Entries)
        {
            var host = start + (word * sizeof(uint));
            if (_entries.TryAdd(guest, host))
            {
                PatchLinks(guest, host);
            }
        }

        ApplyPatches();
    }

    /// <summary>Removes an entry. Everything that led there goes through the runner again.</summary>
    private void Forget(ulong guest)
    {
        _entries.Remove(guest);
        PatchLinks(guest, 0);
        var set = _table + (SetOf(guest) * TableWays * 2);
        for (var way = 0; way < TableWays; way++)
        {
            if (set[way * 2] == guest)
            {
                sharpemu_table_write(set + (way * 2), EmptyKey(SetOf(guest)), 0);
            }
        }
    }

    /// <summary>
    /// Points the links to a guest address at its translation, or with 0 back at the dispatcher. One that is too far
    /// away stays with the dispatcher.
    /// </summary>
    private void PatchLinks(ulong guest, nint host)
    {
        foreach (var (site, stub) in _links.GetValueOrDefault(guest, []))
        {
            _patches.Add(new CodePatch(site, HostCodeMemory.Branch(*(uint*)site, site,
                host != 0 && HostCodeMemory.CanReach(site, host) ? host : stub)));
        }
    }

    private void ApplyPatches()
    {
        HostCodeMemory.Patch(CollectionsMarshal.AsSpan(_patches));
        _patches.Clear();
    }

    /// <summary>Puts a translation where the dispatcher finds it.</summary>
    private void Remember(ulong guest, nint host)
    {
        var number = SetOf(guest);
        var set = _table + (number * TableWays * 2);
        var use = -1;
        for (var way = 0; way < TableWays; way++)
        {
            if (set[way * 2] == guest)
            {
                use = way;
                break;
            }

            if (use < 0 && set[way * 2] == EmptyKey(number))
            {
                use = way;
            }
        }

        if (use < 0)
        {
            use = (int)(_nextWay++ % TableWays);
        }

        sharpemu_table_write(set + (use * 2), guest, (ulong)host);
    }

    internal static ulong SetOf(ulong guest) => (guest ^ (guest >> TableHashShift)) & (TableSets - 1);

    /// <summary>A guest address that belongs to another set.</summary>
    private static ulong EmptyKey(ulong set) => set == 0 ? 1ul : 0;

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _memory.Dispose();
        NativeMemory.Free(_tableMemory);
    }

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial void sharpemu_table_write(ulong* entry, ulong guest, ulong host);

    /// <summary>A branch in a region, and where it goes while its target has no translation.</summary>
    private readonly record struct Link(nint Site, nint Stub);

    private sealed record Region(nint Start, nint End, byte[] Sites,
        (ulong Start, ulong End)[] Spans, int StaleWord, int NotesSeen)
    {
        public bool IsStale { get; set; }

        /// <summary>How often a thread took a detour from it.</summary>
        public int Crossings { get; set; }

        /// <summary>For a detour, the region with the access it stands for.</summary>
        public Region? Origin { get; init; }

        /// <summary>Whether it stands for any guest code from <paramref name="first"/> to <paramref name="last"/>.</summary>
        public bool Covers(ulong first, ulong last)
        {
            foreach (var (start, end) in Spans)
            {
                if (start <= last && end > first)
                {
                    return true;
                }
            }

            return false;
        }
    }
}
