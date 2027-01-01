// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Logging;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Which guest memory windows an encoder that runs a device-address program names resident.
//
// Such a program can dereference any mapped guest page, so the safe answer is every window
// the address table spans - 11 GiB in Demon's Souls in-world. The driver wires every page of
// a named window, touched or not, and that much on top of the image cache does not fit under
// the machine's wire limit. The programs reach far less.
//
// So the encoder names the windows holding the granules the title's programs have been seen
// to reach, kept per title next to the shader cache. Every table entry in a window outside
// that set carries its granule in its page count's upper half; a lookup that lands in one
// reports the granule in a feedback bitmap, and the host names the windows holding that
// granule from the next submission on and adds it to the title's profile.
//
// Such a lookup does NOT read the guest's bytes: a window the command buffer did not name is
// not resident, so its loads read zero and its stores are dropped (measured: a pointer into a
// mapping added mid-run, OwnMemorySceneTests). So no access may depend on learning from a
// miss. Every range the shader compiler evaluated for the program (its planned handles, the
// base and the extent it reaches, BindDeviceAddressRanges) is resolved to the granules it
// spans as the program is bound, before the argument buffer takes the table: a granule not
// yet reached is learned there and named by this submission, the table rewritten with it
// named (NameDeviceAddressRangeReach). What is left to the miss feedback is a handle nothing
// evaluated (da_unplanned counts the bindings with one); a miss there is a wrong read, and
// SHARPEMU_METAL_V2_DA_REACH=0 is what names everything for such a title.
// SHARPEMU_METAL_V2_DA_RANGE_REACH=0 turns the range naming off (misses then read zero
// until learned, as before). The learning is per granule (32 MiB by default), so a reach that
// touches a few pages of a gigabyte does not name the whole gigabyte. The profile is kept
// in granules rather than windows because windows move. Misses are counted in the PERF line
// (da_misses), granules named from ranges in da_range_learned. SHARPEMU_METAL_V2_DA_REACH=0
// names every window the table spans instead.
//
// What a range names, it names before every access, in every submission: such a granule need not be remembered, and
// remembering it only ever adds. A title's memory lies a little differently in every session, so each one added a few
// granules to the profile and none ever left: Demon's Souls named 74 granules (2.4 GB) in the first weeks and 254 (8.1 GB)
// later, wired for good, on a 24 GB machine where macOS then evicts and wires GPU memory again with every submission.
// So a granule only ranges named leaves the set again once none has for a while (MetalDeviceAddressReach.Retire,
// SHARPEMU_METAL_V2_DA_REACH_RECENT, live), and it is not in the profile. Leaving writes the table again, so whatever
// was captured with the old one names its ranges again before it is used (the table version every replay compares). A
// granule learned from a miss stays, and is kept across sessions. A title with a handle nothing evaluated keeps everything
// it ever reached, as before: its accesses are not announced.
internal sealed partial class MetalRenderHost
{
    private static readonly bool DeviceAddressReachEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_REACH") != "0";

    private static readonly bool DeviceAddressRangeReachEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_RANGE_REACH") != "0";

    private MetalDeviceAddressReach? _reach;
    private readonly MetalWindowSet _rangeGranules = new();
    private long _deviceAddressUnplanned;

    // The granules an encoder running a device-address program reaches this submission: the
    // table's granules, narrowed to the reach set when it is on; and the windows it names,
    // those the table's entries in those granules lie in. The table's flags were written
    // against the same windows.
    private readonly MetalWindowSet _deviceAddressNamed = new();
    private readonly MetalWindowSet _deviceAddressNamedWindows = new();

    // The table's granules in the reach set as of this submission, and the table (MetalDeviceAddressTable.Generation)
    // the named windows were found in.
    private readonly MetalWindowSet _deviceAddressReached = new();
    private long _deviceAddressNamedGeneration = -1;

    internal MetalDeviceAddressReach Reach => _reach ??= OpenReach();

    // The title's directory next to its shader cache: the reach profile and the single-copy kill switch.
    private static string TitleProfileDirectory() =>
        SharpEmuPaths.UserPath(
            "pipeline_cache",
            MetalShaderPrewarm.SanitizeTitleId(VideoOutBackendServices.GetApplicationTitleId()),
            "metal-v2");

    /// <summary>Where the reach profile is kept; null: the title's directory (tests give each host its own).</summary>
    internal string? ReachProfileDirectory { get; set; }

    private MetalDeviceAddressReach OpenReach()
    {
        var directory = ReachProfileDirectory ?? TitleProfileDirectory();
        var profile = MetalDeviceAddressReachProfile.Open(directory, _guestMemory.GranuleBytes);
        var missed = MetalDeviceAddressReachProfile.Open(directory, _guestMemory.GranuleBytes, MetalDeviceAddressReachProfile.MissedFileName);
        var reach = new MetalDeviceAddressReach(_guestMemory, profile, missed, recent: LiveSwitches.DeviceAddressRecentReach.Value != 0);
        if (profile is not null)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][INFO] device-address reach seeded: granules={reach.Reached.Count} " +
                $"granule_mb={_guestMemory.GranuleBytes >> 20} reach_mb={_guestMemory.GranuleSetBytes(reach.Reached) >> 20}");
        }

        return reach;
    }

    /// <summary>The feedback buffer a device-address program reports misses into.</summary>
    private ulong ReachFeedbackAddress() => Reach.FeedbackAddress;

    /// <summary>
    /// Takes the granules completed or running submissions reported reaching outside their
    /// named set, names them from now on, and settles the windows this submission names,
    /// whose cuts then stay until it ends. Called once per submission, as its table is
    /// written, so the table's flags and the windows its encoders name agree.
    /// </summary>
    private void BeginDeviceAddressReach()
    {
        var table = _deviceAddressTableBuilder;
        if (DeviceAddressReachEnabled)
        {
            var recent = LiveSwitches.DeviceAddressRecentReach.Value;
            _ = Reach.TakeFeedback(out var misses);
            if (misses != 0 && recent == 2 && Reach.RangesNameAll)
            {
                throw Fatal($"{LiveSwitches.DeviceAddressRecentReach.Name}=verify: {misses} lookups of device-address programs landed in memory " +
                    $"no evaluated range had named: {Reach.DescribeLastMissed()}.");
            }

            Reach.Retire(recent != 0, _submissionSerial);
            // The same granules of the same entries lie in the same windows: nearly every submission's, and finding them
            // walks every entry (~22000 in one title).
            _deviceAddressReached.SetIntersection(table.Granules, Reach.Reached);
            if (!DeviceAddressTableMemo || _deviceAddressNamedGeneration != table.Generation ||
                !_deviceAddressReached.SetEquals(_deviceAddressNamed))
            {
                _deviceAddressNamed.CopyFrom(_deviceAddressReached);
                _deviceAddressNamedWindows.Clear();
                table.AddWindowsOfGranules(_deviceAddressNamed, _deviceAddressNamedWindows);
                _deviceAddressNamedGeneration = table.Generation;
            }
        }
        else
        {
            _deviceAddressNamed.CopyFrom(table.Granules);
            _deviceAddressNamedWindows.CopyFrom(table.Windows);
        }

        _guestMemory.PinWindows(_deviceAddressNamedWindows);
        if (DeviceAddressBufferReuse)
            ResolveDeviceAddressBuffers();
    }

    /// <summary>
    /// Names, for this submission, the granules an evaluated device-address range of a program
    /// being bound spans, so that its accesses read the guest's bytes rather than a window the
    /// command buffer left unnamed (zeros). A granule not yet reached is learned (and persisted);
    /// if the submission's table was already written, it is written again with that granule named
    /// and the windows holding it pinned and named. Called before the argument buffer takes the
    /// table address, so the program reads a table whose flags agree with what is resident.
    /// </summary>
    private void NameDeviceAddressRangeReach(ulong address, ulong size)
    {
        if (!DeviceAddressReachEnabled || !DeviceAddressRangeReachEnabled || size == 0)
        {
            return;
        }

        // The table as of this submission: a range in a mapping added since the last one is found.
        UploadDeviceAddressTable();
        _rangeGranules.Clear();
        _deviceAddressTableBuilder.AddGranulesOverlapping(address, size, _rangeGranules);
        Reach.NoteRange(_rangeGranules, _submissionSerial);
        if (_rangeGranules.IsEmpty || _rangeGranules.IsSubsetOf(_deviceAddressNamed))
        {
            return;
        }

        Reach.LearnBeforeAccess(_rangeGranules);
        SettleReachAgain();
    }

    // Settles the reach again for this submission: BeginDeviceAddressReach names the windows of
    // the granules just learned, pins them and rebuilds the window list; a fresh table carries the flags.
    private void SettleReachAgain()
    {
        _deviceAddressTableSerial = 0;
        UploadDeviceAddressTable();
    }

    /// <summary>
    /// Notes a device-address program bound with a handle nothing evaluated: its reach is the miss feedback's alone, so
    /// everything the title ever reached is named from this submission on. Called, as the above, before the argument buffer
    /// takes the table address.
    /// </summary>
    private void NoteUnplannedDeviceAddressReach()
    {
        _deviceAddressUnplanned++;
        if (DeviceAddressReachEnabled && Reach.NameAllReached())
        {
            SettleReachAgain();
        }
    }

    /// <summary>The windows an encoder that runs a device-address program names.</summary>
    private MetalWindowSet DeviceAddressNamedWindows() => _deviceAddressNamedWindows;

    /// <summary>The reach counters of the PERF line, with the feedback landed so far taken first (tests).</summary>
    internal string DescribeDeviceAddressReachCounters()
    {
        _reach?.TakeFeedback();
        return TakeDeviceAddressReachCounters();
    }

    private string TakeDeviceAddressReachCounters()
    {
        var (misses, learned) = _reach?.TakeCounters() ?? (0, 0);
        var rangeLearned = _reach?.TakeRangeLearned() ?? 0;
        var (rebuilds, full, spansResolved) = _deviceAddressTableBuilder.TakeRebuildCounters();
        return string.Create(
            CultureInfo.InvariantCulture,
            $" da_misses={misses} da_learned={learned} da_range_learned={rangeLearned} " +
            $"da_unplanned={Interlocked.Exchange(ref _deviceAddressUnplanned, 0)} da_named={_deviceAddressNamedWindows.Count} " +
            $"da_named_mb={_guestMemory.WindowSetBytes(_deviceAddressNamedWindows) >> 20} {_reach?.TakeRecentCounters() ?? "da_recent=[off]"} " +
            $"da_buffer_builds={Interlocked.Exchange(ref _deviceAddressBufferBuilds, 0)} " +
            $"da_buffer_reuses={Interlocked.Exchange(ref _deviceAddressBufferReuses, 0)} " +
            $"da_buffer_lookups={Interlocked.Exchange(ref _deviceAddressBufferLookups, 0)} " +
            $"da_table_writes={_deviceAddressTableMemo.TakeWrites()} da_table_copies={_deviceAddressTableMemo.TakeCopies()} " +
            $"da_rebuilds={rebuilds} da_rebuilds_full={full} da_spans_resolved={spansResolved} ") +
            TakeDeviceAddressBandCounters();
    }

    // The device-address side of the [MEM] singlecopy section: the table's trap entries and the
    // stages that store with no evaluated range.
    private string DescribeSingleCopyDeviceAddresses()
    {
        var table = _deviceAddressTableBuilder;
        return string.Create(
            CultureInfo.InvariantCulture,
            $" device_address_writes={DeviceAddressWrites} da_table_entries={table.Count} da_trap_entries={table.TrapEntryCount} " +
            $"da_trap_mb={table.TrapBytes >> 20} da_trap_unflagged={table.TrapUnflagged} " +
            $"da_trap_overflowed={(table.TrapOverflowed ? 1 : 0)}");
    }
}

/// <summary>
/// The device-address reach of a title: the granules its programs were seen to reach, and
/// the feedback words the programs report into (resource_prelude.msl): word 0 counts lookups
/// that landed outside the named set; word 1 counts accesses to single-copy trap entries
/// (MetalDeviceAddressTable.TrapFlag), words 2 and 3 locate the bitmap of backing pages they
/// reached (first word, word count) and word 4 is set in the shadow mode, where such an
/// access goes through; from word 8 one bit per granule, then the trap bitmap.
///
/// A pixel program has no atomics to report with (Gen5MslCodegenOptions.PerPixelDeviceWalks): it stores a byte for each of
/// those bits, behind them, from word 5's place on, and sets word 7 beside one of released memory. A byte is its reporter's
/// alone and is taken with an atomic exchange, so no report is lost: one that lands after the exchange is there for the next take.
/// </summary>
internal sealed class MetalDeviceAddressReach
{
    internal const int MissCountWord = 0;
    internal const int TrapCountWord = 1;
    internal const int TrapBitmapWord = 2;
    internal const int TrapBitmapCountWord = 3;
    internal const int TrapShadowWord = 4;
    internal const int PixelBytesWord = 5;
    internal const int PixelTrapWord = 7;
    internal const int HeaderWords = 8;

    // Submissions whose trap bitmap words may land after their count was taken: the bitmap is
    // scanned for that many more takes after a count.
    private const int TrapRescans = 8;

    private readonly MetalGuestMemory _memory;
    private readonly MetalDeviceAddressReachProfile? _profile;
    private readonly nint _contents;
    private readonly int _bitmapWords;
    private readonly int _trapFirstWord;
    private readonly int _trapWords;
    private readonly int _pixelFirstWord;
    private readonly List<ulong> _learnedGranules = new();
    private long _misses;
    private long _learned;
    private int _trapRescans;
    private int _pixelTrapRescans;

    // Everything the title ever reached (the profile, and what this session learned), and the granules learned from a miss.
    private readonly MetalWindowSet _ever = new();
    private readonly MetalWindowSet _missedGranules = new();
    private readonly MetalDeviceAddressReachProfile? _missed;
    // When a range last named each granule, in milliseconds and submissions; 0: never.
    private readonly long[] _rangeTime;
    private readonly ulong[] _rangeSerial;
    private readonly List<int> _stale = new();
    private bool _recent;
    private long _nextRetire;
    private long _retired;

    public MetalDeviceAddressReach(
        MetalGuestMemory memory, MetalDeviceAddressReachProfile? profile, MetalDeviceAddressReachProfile? missed = null, bool recent = false)
    {
        _memory = memory;
        _profile = profile;
        _missed = missed;
        _recent = recent;
        _rangeTime = new long[memory.GranuleCount];
        _rangeSerial = new ulong[memory.GranuleCount];
        _bitmapWords = (memory.GranuleCount + 31) / 32;
        // One bit per 16 KiB page of the backing, when single-copy chunks can be trapped.
        var trapPages = memory.TrapChunkBytes == 0 ? 0UL : (memory.AliasBytes + DeviceAddressPaging.PageSize - 1) >> DeviceAddressPaging.PageBits;
        _trapFirstWord = HeaderWords + _bitmapWords;
        _trapWords = (int)((trapPages + 31) / 32);
        _pixelFirstWord = _trapFirstWord + _trapWords;
        var words = _pixelFirstWord + ((_bitmapWords + _trapWords) * 8);
        Buffer = memory.CreateResidentSharedBuffer(
            (ulong)words * sizeof(uint), "device-address.reach", out _contents, out var address);
        FeedbackAddress = address;
        unsafe
        {
            var span = new Span<uint>((void*)_contents, words);
            span.Clear();
            span[TrapBitmapWord] = (uint)_trapFirstWord;
            span[TrapBitmapCountWord] = (uint)_trapWords;
            span[TrapShadowWord] = memory.IsSingleCopyShadow ? 1u : 0u;
            span[PixelBytesWord] = (uint)_pixelFirstWord;
        }

        AddProfile(profile, _ever);
        AddProfile(missed, _missedGranules);
        _ever.UnionWith(_missedGranules);
        Reached.CopyFrom(recent ? _missedGranules : _ever);
    }

    private void AddProfile(MetalDeviceAddressReachProfile? profile, MetalWindowSet granules)
    {
        foreach (var granule in profile?.Granules ?? [])
        {
            if (granule < (ulong)_memory.GranuleCount)
            {
                granules.Add((int)granule);
            }
        }
    }

    /// <summary>A granule only ranges named leaves <see cref="Reached"/> when none has for this long, and for as many submissions.</summary>
    internal const long KeepMilliseconds = 20_000;

    /// <summary>The submissions of <see cref="KeepMilliseconds"/> (tests ask for fewer).</summary>
    internal ulong KeepSubmissions { get; set; } = 256;

    /// <summary>How often <see cref="Retire"/> looks.</summary>
    internal const long RetireMilliseconds = 1000;

    /// <summary>The bytes it lets go of at least, since each change makes the windows' residency set anew (tests ask for fewer).</summary>
    internal ulong RetireBytes { get; set; } = 256UL << 20;

    /// <summary>Milliseconds, monotonic (tests replace it).</summary>
    internal Func<long> Clock { get; set; } = static () => Environment.TickCount64;

    /// <summary>Whether every handle of every program bound so far was evaluated, so that ranges name all that is accessed.</summary>
    public bool RangesNameAll { get; private set; } = true;

    /// <summary>A program about to be bound names these granules by an evaluated range.</summary>
    public void NoteRange(MetalWindowSet granules, ulong serial)
    {
        var now = Math.Max(1, Clock());
        foreach (var granule in granules)
        {
            if (granule < _rangeTime.Length)
            {
                _rangeTime[granule] = now;
                _rangeSerial[granule] = serial;
            }
        }
    }

    /// <summary>
    /// A handle nothing evaluated: from now on, all the title ever reached is named, and nothing leaves. True when that adds to
    /// <see cref="Reached"/>.
    /// </summary>
    public bool NameAllReached()
    {
        RangesNameAll = false;
        return Reached.UnionWith(_ever);
    }

    /// <summary>
    /// Lets go of the granules only ranges named and none has for a while; with <paramref name="recent"/> false, puts all the
    /// title ever reached back. Called as a submission's table is written, before anything it binds.
    /// </summary>
    public void Retire(bool recent, ulong serial)
    {
        if (recent != _recent)
        {
            _recent = recent;
            _nextRetire = 0;
            if (!recent)
            {
                Reached.UnionWith(_ever);
            }
        }

        var now = Clock();
        if (!recent || !RangesNameAll || now < _nextRetire)
        {
            return;
        }

        _nextRetire = now + RetireMilliseconds;
        _stale.Clear();
        foreach (var granule in Reached)
        {
            if (!_missedGranules.Contains(granule) &&
                (_rangeTime[granule] == 0 || (now - _rangeTime[granule] > KeepMilliseconds && serial - _rangeSerial[granule] > KeepSubmissions)))
            {
                _stale.Add(granule);
            }
        }

        if ((ulong)_stale.Count * _memory.GranuleBytes < RetireBytes)
        {
            return;
        }

        foreach (var granule in _stale)
        {
            Reached.Remove(granule);
        }

        Interlocked.Add(ref _retired, _stale.Count);
    }

    private readonly List<ulong> _lastMissed = new();

    /// <summary>The granules the last misses were in.</summary>
    public string DescribeLastMissed() =>
        _lastMissed.Count == 0 ? "in granules named by now" : "granules " + MetalDeviceAddressReachProfile.Line(_lastMissed);

    /// <summary>What <see cref="Retire"/> did, for the PERF line; reset.</summary>
    public string TakeRecentCounters() => string.Create(
        CultureInfo.InvariantCulture,
        $"da_recent=[on={(_recent && RangesNameAll ? 1 : 0)} reached={Reached.Count} ever={_ever.Count} missed={_missedGranules.Count} " +
        $"retired={Interlocked.Exchange(ref _retired, 0)}]");

    public nint Buffer { get; }

    public ulong FeedbackAddress { get; }

    /// <summary>Where the flat table's notes point (<see cref="MetalFlatAddressTable"/>): the bits the search sets itself.</summary>
    public MetalFlatFeedback FlatFeedback =>
        new(HeaderWords * 32, (uint)_trapFirstWord * 32, (uint)_trapWords * 32, _memory.IsSingleCopyShadow);

    /// <summary>The granules the title's device-address programs are known to reach.</summary>
    public MetalWindowSet Reached { get; } = new();

    /// <summary>Reads and clears the feedback; returns how many granules it added.</summary>
    public int TakeFeedback() => TakeFeedback(out _);

    public unsafe int TakeFeedback(out uint misses)
    {
        var words = (int*)_contents;
        misses = (uint)Interlocked.Exchange(ref words[MissCountWord], 0);
        Interlocked.Add(ref _misses, misses);
        var added = 0;
        for (var word = 0; word < _bitmapWords; word++)
        {
            if (Volatile.Read(ref words[HeaderWords + word]) == 0)
            {
                continue;
            }

            for (var bits = (uint)Interlocked.Exchange(ref words[HeaderWords + word], 0); bits != 0; bits &= bits - 1)
            {
                var granule = (word * 32) + System.Numerics.BitOperations.TrailingZeroCount(bits);
                added += Missed(granule) ? 1 : 0;
            }
        }

        // A few hundred bytes every submission: the pixel programs' misses.
        var bytes = new Span<byte>(words + _pixelFirstWord, _memory.GranuleCount);
        for (var granule = NextReport(bytes, 0); granule >= 0; granule = NextReport(bytes, granule + 1))
        {
            misses++;
            Interlocked.Increment(ref _misses);
            added += Missed(granule) ? 1 : 0;
        }

        if (_learnedGranules.Count != 0)
        {
            Interlocked.Add(ref _learned, added);
            _profile?.Learn(_learnedGranules);
            _missed?.Learn(_learnedGranules);
            _lastMissed.Clear();
            _lastMissed.AddRange(_learnedGranules);
            _learnedGranules.Clear();
        }

        return added;
    }

    // Named meanwhile or not, an access nothing announced was in the granule: it stays from now on.
    private bool Missed(int granule)
    {
        if (granule >= _memory.GranuleCount)
        {
            return false;
        }

        if (_missedGranules.Add(granule))
        {
            _learnedGranules.Add((ulong)granule);
            _ever.Add(granule);
        }

        return Reached.Add(granule);
    }

    // The next byte a pixel program set, from `first` on, taken; -1 for none.
    private static int NextReport(Span<byte> bytes, int first)
    {
        while (first < bytes.Length)
        {
            var found = bytes[first..].IndexOfAnyExcept((byte)0);
            if (found < 0)
            {
                return -1;
            }

            first += found;
            if (Interlocked.Exchange(ref bytes[first], 0) != 0)
            {
                return first;
            }

            first++;
        }

        return -1;
    }

    public (long Misses, long Learned) TakeCounters() =>
        (Interlocked.Exchange(ref _misses, 0), Interlocked.Exchange(ref _learned, 0));

    /// <summary>
    /// Adds the granules of <paramref name="granules"/> not yet reached, as an evaluated range
    /// names them before any access: they are named from the caller's submission on, and
    /// persisted like a learned miss unless they leave again (<see cref="Retire"/>). Returns how many it added.
    /// </summary>
    public int LearnBeforeAccess(MetalWindowSet granules)
    {
        foreach (var granule in granules)
        {
            if (granule < _memory.GranuleCount && Reached.Add(granule))
            {
                _ever.Add(granule);
                _learnedGranules.Add((ulong)granule);
            }
        }

        var added = _learnedGranules.Count;
        if (added != 0)
        {
            Interlocked.Add(ref _rangeLearned, added);
            if (!_recent || !RangesNameAll)
            {
                _profile?.Learn(_learnedGranules);
            }

            _learnedGranules.Clear();
        }

        return added;
    }

    private long _rangeLearned;

    /// <summary>Granules an evaluated range named before its access since the last take.</summary>
    public long TakeRangeLearned() => Interlocked.Exchange(ref _rangeLearned, 0);

    /// <summary>
    /// Takes the trap hits submissions reported: how many accesses reached a trap entry, and
    /// the backing pages they reached (added to <paramref name="pages"/>). The bitmap is only
    /// scanned after a count, and for a few takes more, since a bit may land after its count.
    /// </summary>
    public unsafe long TakeTrapHits(List<ulong> pages)
    {
        if (_trapWords == 0)
        {
            return 0;
        }

        var words = (int*)_contents;
        var hits = (long)(uint)Interlocked.Exchange(ref words[TrapCountWord], 0);
        if (Rescans(hits != 0, ref _trapRescans))
        {
            var bitmap = new ReadOnlySpan<int>(words + _trapFirstWord, _trapWords);
            for (var start = 0; start < bitmap.Length;)
            {
                var found = bitmap[start..].IndexOfAnyExcept(0);
                if (found < 0)
                {
                    break;
                }

                var word = start + found;
                for (var bits = (uint)Interlocked.Exchange(ref words[_trapFirstWord + word], 0); bits != 0; bits &= bits - 1)
                {
                    pages.Add(((ulong)word * 32) + (ulong)System.Numerics.BitOperations.TrailingZeroCount(bits));
                }

                start = word + 1;
            }
        }

        // About a megabyte of a 16 GiB backing, read after a pixel program's trap only. Its hits count as pages.
        if (Rescans(Interlocked.Exchange(ref words[PixelTrapWord], 0) != 0, ref _pixelTrapRescans))
        {
            var bytes = new Span<byte>(words + _pixelFirstWord + (_bitmapWords * 8), _trapWords * 32);
            for (var page = NextReport(bytes, 0); page >= 0; page = NextReport(bytes, page + 1))
            {
                pages.Add((ulong)page);
                hits++;
            }
        }

        return hits;
    }

    // Whether the reports are read now: after a count, and for a few takes more.
    private static bool Rescans(bool counted, ref int left)
    {
        if (counted)
        {
            left = TrapRescans;
            return true;
        }

        return left != 0 && left-- != 0;
    }
}

/// <summary>
/// A title's device-address reach, persisted: the granules of the guest backing its programs
/// were seen to reach. The first line names the granule size (<c>granule_bits=N</c>); every
/// later line is the hexadecimal granule numbers of one learn, appended as they are learned and
/// read back as a union. A profile written at another granule size is converted on open (a
/// coarser granule becomes all the finer ones it holds, a finer one the coarser one holding it)
/// and rewritten. The v2 profile of the 1 GiB layout is not read: it learned whole windows, so
/// it would name gigabytes the programs never reached. A granule the layout of a later start no
/// longer maps there only names a window more; one it misses is learned again on first touch.
/// </summary>
internal sealed class MetalDeviceAddressReachProfile
{
    internal const string FileName = "device-address-reach-v3.txt";

    /// <summary>The granules learned from a miss alone, in the same form.</summary>
    internal const string MissedFileName = "device-address-missed-v1.txt";
    private const string Header = "granule_bits=";

    private readonly string _path;

    private MetalDeviceAddressReachProfile(string path, HashSet<ulong> granules)
    {
        _path = path;
        Granules = granules;
    }

    public HashSet<ulong> Granules { get; }

    public static MetalDeviceAddressReachProfile? Open(string directory, ulong granuleBytes, string fileName = FileName)
    {
        try
        {
            Directory.CreateDirectory(directory);
            var path = Path.Combine(directory, fileName);
            var bits = System.Numerics.BitOperations.TrailingZeroCount(granuleBytes);
            var (storedBits, stored) = Load(path);
            var granules = Convert(stored, storedBits ?? bits, bits);
            if (storedBits != bits)
            {
                File.WriteAllText(path, HeaderLine(bits) + "\n" + (granules.Count != 0 ? Line(granules) + "\n" : string.Empty));
            }

            return new MetalDeviceAddressReachProfile(path, granules);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Device-address reach could not be read: {exception.Message}");
            return null;
        }
    }

    internal static string HeaderLine(int granuleBits) =>
        Header + granuleBits.ToString(CultureInfo.InvariantCulture);

    /// <summary>The granule bits the file was written at (null when it has no header) and its granules.</summary>
    internal static (int? GranuleBits, HashSet<ulong> Granules) Load(string path)
    {
        var granules = new HashSet<ulong>();
        int? bits = null;
        if (!File.Exists(path))
        {
            return (bits, granules);
        }

        foreach (var line in File.ReadLines(path))
        {
            if (line.StartsWith(Header, StringComparison.Ordinal))
            {
                if (int.TryParse(line.AsSpan(Header.Length), NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed) &&
                    parsed is >= 14 and < 40)
                {
                    bits = parsed;
                }

                continue;
            }

            foreach (var text in line.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (ulong.TryParse(text, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var granule))
                {
                    granules.Add(granule);
                }
            }
        }

        // Granules without a header have no known size; they are dropped rather than guessed.
        return bits is null ? (null, new HashSet<ulong>()) : (bits, granules);
    }

    /// <summary>The same backing reach expressed in granules of another size.</summary>
    internal static HashSet<ulong> Convert(HashSet<ulong> granules, int fromBits, int toBits)
    {
        if (fromBits == toBits)
        {
            return granules;
        }

        var converted = new HashSet<ulong>();
        foreach (var granule in granules)
        {
            if (fromBits > toBits)
            {
                var per = 1UL << (fromBits - toBits);
                for (var fine = 0UL; fine < per; fine++)
                {
                    converted.Add((granule << (fromBits - toBits)) + fine);
                }
            }
            else
            {
                converted.Add(granule >> (toBits - fromBits));
            }
        }

        return converted;
    }

    internal static string Line(IEnumerable<ulong> granules) =>
        string.Join(',', granules.Order().Select(granule => granule.ToString("X", CultureInfo.InvariantCulture)));

    public void Learn(IReadOnlyCollection<ulong> granules)
    {
        var added = granules.Where(Granules.Add).ToList();
        if (added.Count == 0)
        {
            return;
        }

        try
        {
            File.AppendAllText(_path, Line(added) + "\n");
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Device-address reach could not be written: {exception.Message}");
        }
    }
}
