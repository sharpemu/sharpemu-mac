// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.GpuSplit;

/// <summary>Where a <see cref="RemoteGuestAddressSpace"/> sends the page protections it is asked for.</summary>
internal interface IProtectionRequests
{
    /// <summary>Sends one request to the guest process and returns its number; 0 when it could not be sent.</summary>
    ulong Request(ulong address, ulong size, GuestPageProtection guestAccess, GuestPageProtection access, ProtectRequestFlags flags);

    /// <summary>The number of the last request sent.</summary>
    ulong LastRequested { get; }

    /// <summary>Waits until the guest process applied request <paramref name="sequence"/> and every one before it.</summary>
    bool WaitApplied(ulong sequence);
}

/// <summary>The GPU-interest page summary as the GPU process writes it (<see cref="SplitSharedState"/>).</summary>
internal interface IInterestSummary
{
    void SetPage(ulong address);

    void ClearPage(ulong address);
}

/// <summary>
/// Guest memory as the GPU process sees it, behind the interfaces the GPU backend is written
/// against (docs/macos/split-protocol.md, "Memory").
/// </summary>
/// <remarks>
/// <para><b>Bytes.</b> Reads and writes go through the mirror of the backing, found through the
/// shared view table (<see cref="GuestMirrorTranslator"/>): the mirror is always mapped whole, so
/// a range the guest process just unmapped reads stale bytes instead of faulting.
/// <see cref="IGuestBackedSpace.TryResolveBackingAlias"/> hands out mirror addresses (the GPU
/// windows are made over the mirror, <see cref="BackingAliasRange"/>), and
/// <see cref="TryResolveBackedHostView"/> replica addresses (guest address + K), after syncing the
/// replica so the views it names exist here. Memory the backing does not hold (module images, the
/// guest allocator arena, HLE data) is private to the guest process: every access to it fails, and
/// the first few are reported with the address.</para>
///
/// <para><b>Protections.</b> The guest process owns them. The page guard of this process derives
/// them as in one process and this space sends each one there; one that takes rights away waits
/// until it is applied, so nothing relies on a watch the guest can still write through. One that
/// gives rights back does not wait: the guest process's fault path waits for it instead (see
/// <see cref="SplitGpuHost"/>). The guard's watch changes keep the GPU-interest summary.</para>
///
/// <para>The GPU side never allocates or maps guest memory: those members refuse.</para>
/// </remarks>
internal sealed unsafe class RemoteGuestAddressSpace :
    ICpuMemory, IGuestBackedSpace, IGuestAddressSpace, IGuestDerivedProtectionAddressSpace, IPageWatchObserver,
    IProtectionBatchSpace, IPendingWritebackSource
{
    private const int MaxMissReports = 16;

    private readonly ulong _mirrorBase;
    private readonly ulong _mirrorBytes;
    private readonly GuestMirrorTranslator _translator;
    private readonly GuestReplica? _replica;
    private readonly IProtectionRequests _protections;
    private readonly IInterestSummary _summary;
    private int _missReports;
    private long _misses;
    private long _suppressedMissReports;
    private long _nullBaseMisses;
    private long _lineFillMisses;
    private long _releasedMisses;
    private long _nextMissSummary = FirstMissSummary;
    // After the report cap, one summary line at 64 misses, then each time the count has grown fourfold.
    private const long FirstMissSummary = 64;

    public RemoteGuestAddressSpace(HostBackingObject mirror, GuestMirrorTranslator translator, GuestReplica? replica,
        ulong chunkBytes, ulong objectBytes, IProtectionRequests protections, IInterestSummary summary)
    {
        ArgumentNullException.ThrowIfNull(mirror);
        _mirrorBase = mirror.AliasBase;
        _mirrorBytes = Math.Min(mirror.Size, translator.MirrorBytes);
        _translator = translator;
        _replica = replica;
        BackingChunkBytes = chunkBytes;
        BackingObjectBytes = chunkBytes == 0 ? 0 : objectBytes;
        _protections = protections;
        _summary = summary;
    }

    /// <summary>The pending-writeback summary the GPU caches keep for the guest process (null: none is kept).</summary>
    public IPendingWritebackPages? PendingWritebacks { get; set; }

    /// <summary>Accesses to memory the backing does not hold.</summary>
    public long PrivateMemoryMisses => Interlocked.Read(ref _misses);

    /// <summary>Misses of reads through a null resource base (GuestReadContext.NullBase): read as zero by design, not reported one by one.</summary>
    public long NullBaseMisses => Interlocked.Read(ref _nullBaseMisses);

    /// <summary>Word line fills that found no memory: not reported themselves, but with the word read that follows them.</summary>
    public long LineFillMisses => Interlocked.Read(ref _lineFillMisses);

    /// <summary>Misses of pages the guest released under a read that looks at them again (GuestReadContext.Released): not reported one by one.</summary>
    public long ReleasedMisses => Interlocked.Read(ref _releasedMisses);

    /// <summary>Misses past the report cap, counted instead of printed.</summary>
    public long SuppressedMissReports => Interlocked.Read(ref _suppressedMissReports);

    /// <summary>Where miss reports go (tests capture them).</summary>
    internal Action<string> ReportLine { get; set; } = static line => Console.Error.WriteLine(line);

    // ---- ICpuMemory ----

    public bool TryRead(ulong virtualAddress, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        fixed (byte* target = destination)
        {
            return Copy(virtualAddress, (ulong)destination.Length, target, toGuest: false);
        }
    }

    // A write the GPU side makes (command-processor stores, labels) is a managed write to this
    // process's GPU memory manager, exactly as a write through the guest address space is in one
    // process: the caches hear of it before and after it lands.
    public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty)
        {
            return true;
        }

        var size = (ulong)source.Length;
        if (!IsBackedRange(virtualAddress, size))
        {
            NoteMiss(virtualAddress, size, "write");
            return false;
        }

        if (GpuWriteRing.KeepsHostStores)
        {
            GpuWriteRing.RecordHostStore(virtualAddress, source);
        }

        GuestGpuMemoryHook.MarkCpuWrite(virtualAddress, size);
        bool written;
        fixed (byte* bytes = source)
        {
            written = Copy(virtualAddress, size, bytes, toGuest: true);
        }

        GuestGpuMemoryHook.MarkCpuWriteLanded(virtualAddress, size);
        return written;
    }

    public bool TryCompare(ulong virtualAddress, ReadOnlySpan<byte> expected, out bool equal)
    {
        equal = false;
        if (expected.IsEmpty)
        {
            equal = true;
            return true;
        }

        var size = (ulong)expected.Length;
        var done = 0UL;
        while (done < size)
        {
            if (!TryPiece(virtualAddress + done, size - done, out var pointer, out var take))
            {
                NoteMiss(virtualAddress, size, "compare", virtualAddress + done);
                return false;
            }

            if (!new ReadOnlySpan<byte>((void*)pointer, (int)take).SequenceEqual(expected.Slice((int)done, (int)take)))
            {
                return true;
            }

            done += take;
        }

        equal = true;
        return true;
    }

    public bool CanRead(ulong address, ulong size) => IsBackedRange(address, size);

    // The table is the guest process's live one, so a range it unmapped after the stream was submitted reads as not
    // backed here; the view log says whether and when (change numbers) the first missing byte was mapped or unmapped.
    public string DescribeReadRange(ulong address, ulong size)
    {
        if (IsBackedRange(address, size))
            return $"GPU process: guest 0x{address:X16}+0x{size:X} is in the shared backing.";
        var failed = address;
        while (failed < address + size && TryPiece(failed, address + size - failed, out _, out var take)) failed += take;
        return $"GPU process: guest 0x{address:X16}+0x{size:X} is not in the shared backing from 0x{failed:X16} " +
            $"(unmapped, or memory private to the guest process: module images, the guest allocator arena or HLE data). " +
            DescribeViewChanges(failed, 4);
    }

    // The last map and unmap records of the guest's view log that cover address, newest first, out of the 65536 newest
    // changes the ring may still hold. "none" with a short ring means the range was never a backed view in that window.
    internal string DescribeViewChanges(ulong address, int limit)
    {
        var sequence = _translator.ChangeSequence;
        var text = new System.Text.StringBuilder(
            $"view log: complete={_translator.IsComplete} changes={sequence} replica_replayed={_replica?.ReplayedSequence.ToString() ?? "none"} covering=[");
        var first = sequence > 65536 ? sequence - 65536 : 0;
        var reported = 0;
        for (var number = sequence; number > first && reported < limit;)
        {
            if (_translator.TryReadChange(--number, out var change) && change.Kind != GuestViewLogKind.Protect &&
                address >= change.Address && address - change.Address < change.Size)
            {
                text.Append(reported == 0 ? "" : "; ").Append(
                    $"n={number} ({sequence - number} changes ago) {change.Kind} 0x{change.Address:X16}+0x{change.Size:X} offset=0x{change.Offset:X}");
                reported++;
            }
        }

        return text.Append(reported == 0 ? "none]" : "]").ToString();
    }

    // ---- IGuestBackedSpace ----

    // The guest process's own view log is the journal: the Metal device-address table resolves only what it names
    // (MetalDeviceAddressTable.Rebuild) instead of every mapped page at each of the guest's maps and unmaps.
    public bool TryCollectMappingChanges(long since, List<(ulong Address, ulong Size)> changes, out long now) =>
        _translator.TryCollectMappingChanges(since, changes, out now);

    public long MappingGeneration => unchecked((long)_translator.MappingGeneration);

    public bool TryHoldRange(ulong address, ulong size) => false;

    public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address)
    {
        address = 0;
        return false;
    }

    public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure)
    {
        failure = default;
        return false;
    }

    public bool TryUnmapBacked(ulong address, ulong size) => false;

    public bool TryClearBacking(ulong offset, ulong size) => false;

    public ulong BackingChunkBytes { get; }

    public ulong BackingObjectBytes { get; }

    public bool IsBackedView(ulong address) => _translator.TryGetOffset(address, out _, out _);

    public bool IsBackedRange(ulong address, ulong size)
    {
        if (size == 0 || size > ulong.MaxValue - address)
        {
            return false;
        }

        var done = 0UL;
        while (done < size)
        {
            if (!TryPiece(address + done, size - done, out _, out var take))
            {
                return false;
            }

            done += take;
        }

        return true;
    }

    public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data)
    {
        if (data.IsEmpty)
        {
            return true;
        }

        fixed (byte* bytes = data)
        {
            return Copy(address, (ulong)data.Length, bytes, toGuest: true);
        }
    }

    public bool TryReadBacking(ulong address, Span<byte> data)
    {
        if (data.IsEmpty)
        {
            return true;
        }

        fixed (byte* bytes = data)
        {
            return Copy(address, (ulong)data.Length, bytes, toGuest: false);
        }
    }

    // The mirror is mapped for the life of the process; chunks the guest process releases read
    // zero through it, as through its own alias.
    public bool TryEnterBackingAliasAccess() => true;

    public void ExitBackingAliasAccess()
    {
    }

    public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias) =>
        _translator.TryTranslate(address, size, out alias);

    public bool TryResolveBackingAliasSpan(ulong address, ulong size, out ulong alias) =>
        _translator.TryTranslate(address, size, out alias);

    public bool TryResolveBackedHostView(ulong address, ulong size, out ulong host)
    {
        host = 0;
        if (_replica is not { } replica || !replica.Covers(address, size) || !IsBackedRange(address, size))
        {
            return false;
        }

        // The table above is the guest process's live one; the replica follows its log only at
        // sync points. Syncing here makes every view the check found exist at its address + K.
        replica.Sync();
        if (!replica.IsComplete)
        {
            return false;
        }

        host = replica.HostAddress(address);
        return true;
    }

    public (ulong Base, ulong Size) BackingAliasRange => (_mirrorBase, _mirrorBytes);

    // ---- IGuestAddressSpace ----

    // Protections are applied in the guest process, under Rosetta: 4 KiB pages, whatever this
    // process's own page is.
    public ulong ProtectionPageSize => TrackerLayout.PageBytes;

    public ulong AllocateAt(ulong desiredAddress, ulong size, bool executable = true, bool allowAlternative = true) =>
        throw new NotSupportedException("The GPU process never allocates guest memory.");

    public bool TryBackFixedRange(ulong address, ulong size, bool executable) => false;

    public bool TryAllocateAtOrAbove(ulong desiredAddress, ulong size, bool executable, ulong alignment, out ulong actualAddress)
    {
        actualAddress = 0;
        return false;
    }

    public bool TryEnsureRangeCommitted(ulong address, ulong size) => false;

    public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address)
    {
        address = 0;
        return false;
    }

    public bool TryFreeGuestMemory(ulong address) => false;

    public bool TryProtect(ulong address, ulong size, GuestPageProtection protection)
    {
        // Without the guest's own protection it cannot tell taking rights from giving them back.
        var sequence = _protections.Request(address, size, protection, protection, ProtectRequestFlags.None);
        if (sequence != 0)
        {
            _ = WaitAppliedTimed(sequence);
        }

        return true;
    }

    public bool TryApplyDerivedProtection(ulong address, ulong size, GuestPageProtection guestAccess,
        GuestPageProtection derivedAccess, bool ordinaryEnrollment)
    {
        if ((derivedAccess & ~guestAccess) != 0)
        {
            return false;
        }

        var flags = ProtectRequestFlags.Derived | (ordinaryEnrollment ? ProtectRequestFlags.OrdinaryEnrollment : 0);
        var sequence = _protections.Request(address, size, guestAccess, derivedAccess, flags);
        // A watch's protection takes rights from the guest: nothing may rely on the watch until the
        // guest process applied it. A failed wait is reported by the requests; returning false
        // here would only make the page guard fail the whole process.
        if (sequence != 0 && derivedAccess != guestAccess)
        {
            if (t_batchDepth != 0 && BatchingEnabled)
            {
                // Inside a watch change: the guard waits once, after its block locks are released.
                // (Requests are applied in order, so the last one's number covers the rest.)
                if (sequence > t_batchSequence) t_batchSequence = sequence;
                RaisePending(sequence);
            }
            else
            {
                _ = WaitAppliedTimed(sequence);
            }
        }

        return true;
    }

    // ---- IProtectionBatchSpace ----

    // SHARPEMU_SPLIT_BATCH_PROTECT=0 waits for every protection where it is made, as before.
    private static readonly bool BatchingEnabled = !string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_SPLIT_BATCH_PROTECT"), "0", StringComparison.Ordinal);

    // The depth of the watch changes this thread is inside, and the highest protection number it
    // left unconfirmed in them.
    [ThreadStatic]
    private static int t_batchDepth;

    [ThreadStatic]
    private static ulong t_batchSequence;

    // The highest number any thread left unconfirmed in a batch. A thread whose watch change found
    // the pages already watched by another (whose protection that thread has not confirmed yet) sent
    // nothing of its own, but must not return before that protection is applied: the old wait under
    // the block lock held it back, so it waits for this number as well.
    private long _pendingSequence;

    public void BeginProtectionBatch() => t_batchDepth++;

    public void EndProtectionBatch()
    {
        if (--t_batchDepth != 0)
        {
            return;
        }

        var own = t_batchSequence;
        t_batchSequence = 0;
        var target = Math.Max(own, (ulong)Interlocked.Read(ref _pendingSequence));
        if (target == 0)
        {
            return;
        }

        _ = WaitAppliedTimed(target);
        // Applied (or the wait failed and was reported): nothing is pending up to target any more.
        var pending = Interlocked.Read(ref _pendingSequence);
        while ((ulong)pending <= target && pending != 0 &&
               Interlocked.CompareExchange(ref _pendingSequence, 0, pending) != pending)
        {
            pending = Interlocked.Read(ref _pendingSequence);
        }
    }

    private void RaisePending(ulong sequence)
    {
        var current = Interlocked.Read(ref _pendingSequence);
        while ((ulong)current < sequence)
        {
            var observed = Interlocked.CompareExchange(ref _pendingSequence, (long)sequence, current);
            if (observed == current)
            {
                break;
            }

            current = observed;
        }
    }

    private bool WaitAppliedTimed(ulong sequence)
    {
        if (!SplitCrossingStats.Enabled)
        {
            return _protections.WaitApplied(sequence);
        }

        var start = Stopwatch.GetTimestamp();
        var applied = _protections.WaitApplied(sequence);
        SplitCrossingStats.Count(SplitCrossing.ProtectWait);
        SplitCrossingStats.Time(SplitCrossing.ProtectWait, Stopwatch.GetTimestamp() - start);
        return applied;
    }

    // ---- IPageWatchObserver ----

    // Called once per page whose watched state changes, under the page guard's block lock: every
    // page of a block (and every bit of its summary words) changes under that one lock.
    public void OnPageWatchChanged(ulong page, bool watched)
    {
        if (page >= TrackerLayout.SpaceBytes)
        {
            return;
        }

        if (watched)
        {
            _summary.SetPage(page);
        }
        else
        {
            _summary.ClearPage(page);
        }
    }

    // ---- pieces ----

    // The mirror address of the run holding address, and how much of [address, address + left) it covers.
    private bool TryPiece(ulong address, ulong left, out ulong pointer, out ulong take)
    {
        pointer = take = 0;
        if (!_translator.TryGetOffset(address, out var offset, out var contiguous) || contiguous == 0 || offset >= _mirrorBytes)
        {
            return false;
        }

        take = Math.Min(Math.Min(contiguous, left), _mirrorBytes - offset);
        pointer = _mirrorBase + offset;
        return true;
    }

    private bool Copy(ulong address, ulong size, byte* bytes, bool toGuest)
    {
        if (size > ulong.MaxValue - address)
        {
            return false;
        }

        var done = 0UL;
        while (done < size)
        {
            if (!TryPiece(address + done, size - done, out var pointer, out var take))
            {
                NoteMiss(address, size, toGuest ? "write" : "read", address + done);
                return false;
            }

            if (toGuest)
            {
                Buffer.MemoryCopy(bytes + done, (void*)pointer, take, take);
            }
            else
            {
                Buffer.MemoryCopy((void*)pointer, bytes + done, take, take);
            }

            done += take;
        }

        return true;
    }

    // One event per failed request: a word line fill that misses (GuestReadContext.LineFill) is not reported itself but
    // with the word read that follows it, and names who asked (GuestReadContext.Describe). A miss through a null
    // resource base is read as zero by design (GuestReadContext.NullBase): counted, its first one named once.
    private void NoteMiss(ulong address, ulong size, string access, ulong? failedAddress = null)
    {
        if (GuestReadContext.LineFill)
        {
            Interlocked.Increment(ref _lineFillMisses);
            GuestReadContext.NoteLineMiss(address, size);
            return;
        }

        var misses = Interlocked.Increment(ref _misses);
        if (GuestReadContext.Released)
        {
            Interlocked.Increment(ref _releasedMisses);
            NoteMissSummary(misses);
            return;
        }

        var line = GuestReadContext.TakeLineMiss(address, size, out var lineAddress, out var lineSize)
            ? $" (its word line 0x{lineAddress:X16}+0x{lineSize:X} failed first)" : "";
        if (GuestReadContext.NullBase)
        {
            if (Interlocked.Increment(ref _nullBaseMisses) == 1)
            {
                ReportLine(
                    $"[GPU-SPLIT][INFO] GPU {access} of guest 0x{address:X16}+0x{size:X} through a null resource base found no memory{line}; " +
                    $"it reads as zero by design, later ones are counted (null_base=): {GuestReadContext.Describe()}.");
            }

            NoteMissSummary(misses);
            return;
        }

        var report = Interlocked.Increment(ref _missReports);
        if (report > MaxMissReports)
        {
            Interlocked.Increment(ref _suppressedMissReports);
            NoteMissSummary(misses);
            return;
        }

        ReportLine(
            $"[GPU-SPLIT][WARN] GPU {access} of guest 0x{address:X16}+0x{size:X} failed: not in the shared backing " +
            $"(unmapped, private, or outside the mirrored range){line}. {GuestReadContext.Describe()}" +
            (report == MaxMissReports ? $" (report {MaxMissReports} of {MaxMissReports}; later misses are counted in summaries)" : ""));
        if (report == 1)
        {
            ReportLine($"[GPU-SPLIT][MISS-STACK] {Environment.StackTrace}");
        }

        if (Environment.GetEnvironmentVariable("SHARPEMU_SPLIT_MISS_DETAILS") == "1")
        {
            var failed = failedAddress ?? address;
            var snapshot = _translator.Snapshot();
            var before = snapshot.LastOrDefault(entry => entry.Address <= failed);
            var after = snapshot.FirstOrDefault(entry => entry.Address > failed);
            var sequence = _translator.ChangeSequence;
            ReportLine($"[GPU-SPLIT][MISS] first=0x{failed:X16} generation={_translator.MappingGeneration} " +
                $"complete={_translator.IsComplete} mirror_bytes=0x{_mirrorBytes:X} changes={sequence} " +
                $"before=[0x{before.Address:X16},0x{before.End:X16}) offset=0x{before.Offset:X} " +
                $"after=[0x{after.Address:X16},0x{after.End:X16}) offset=0x{after.Offset:X}");
            ReportLine($"[GPU-SPLIT][MISS-CHANGE] {DescribeViewChanges(failed, 16)}");
        }
    }

    // After the report cap: one line at 64 misses and each time the count has grown fourfold since.
    private void NoteMissSummary(long misses)
    {
        var next = Interlocked.Read(ref _nextMissSummary);
        if (misses < next || Interlocked.CompareExchange(ref _nextMissSummary, next * 4, next) != next)
        {
            return;
        }

        ReportLine($"[GPU-SPLIT][INFO] GPU accesses outside the shared backing: misses={misses} " +
            $"reported={Math.Min(Volatile.Read(ref _missReports), MaxMissReports)} suppressed={SuppressedMissReports} " +
            $"null_base={NullBaseMisses} line_fills={LineFillMisses} released={ReleasedMisses}.");
    }
}
