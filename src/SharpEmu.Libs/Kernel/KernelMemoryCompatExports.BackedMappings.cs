// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.Libs.Agc;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    private const int MemoryNoSpace = unchecked((int)0x8002000C);
    private const int MemoryAccessDenied = unchecked((int)0x8002000D);
    private const int MemoryFault = unchecked((int)0x8002000E);
    private const int MemoryInvalidArgument = unchecked((int)0x80020016);
    // Titles use sceKernelReserveVirtualRange as an address-space reservation
    // primitive. Some of them ask for hundreds of GiB even though only small
    // portions are ever mapped. Windows cannot always create one contiguous
    // placeholder that large after the executable and runtime are loaded.
    private const ulong SparseReservationThreshold = 0x10_0000_0000UL;
    // macOS reserves 0x10_0000_0000..0x70_0000_0000 for graphics memory (see
    // DefaultMapSearchBase), so sparse reservations start above that window there.
    private static ulong SparseReservationBase =>
        GuestVaHole.SkipsSearch || GuestVaHole.BlocksFixed ? GuestVaHole.SearchEnd : 0x40_0000_0000UL;
    private const ulong UserAddressLimit = GuestMemoryLayout.UserAreaEnd;

    // The span of the reservations that had to be placed past the console's application area,
    // because the host blocks the area's start and the range was too large for what is left of it
    // (length 0: none). From the first one on the area ends at GuestVaHole.ExtendedAreaEnd for this
    // title: kernel-chosen placements that find no room below the console's end and the PRT area
    // follow it. It is kept when such a reservation is unmapped (the title was told its addresses);
    // ResetBackingMappings clears it. Guarded by _memoryGate.
    private static (ulong Address, ulong Length) _pastAreaReservation;
    private static int _relocatedIntoPastAreaReservation;
    private static int _pastAreaReservationLogs;
    private static int _pastAreaRefusalLogs;

    // Where the application area ends for this title.
    internal static ulong ApplicationAreaEnd
    {
        get
        {
            lock (_memoryGate)
                return _pastAreaReservation.Length != 0 ? GuestVaHole.ExtendedAreaEnd : UserAddressLimit;
        }
    }

    internal static int FixedRequestsRelocatedIntoPastAreaReservation => Volatile.Read(ref _relocatedIntoPastAreaReservation);

    // A fixed request inside the host's blocked window, moved to where the kernel keeps it
    // (GuestVaHole.RelocateFixedRequest). A reservation placed past the console's area covers the
    // range the window's addresses are kept in, so such a request lands inside it and the two name
    // the same memory: the title's later mapping there by an address derived from its base would
    // replace it. Nothing can be placed elsewhere, so it is served and said. Every fixed request
    // that maps or reserves comes through here; a memory pool's commits and moves act inside the
    // pool's reservation, which did.
    private static ulong RelocateFixedRequest(ulong requested, ulong length)
    {
        var relocated = GuestVaHole.RelocateFixedRequest(requested, length);
        if (relocated == requested)
            return relocated;
        (ulong Address, ulong Length) reservation;
        lock (_memoryGate)
            reservation = _pastAreaReservation;
        if (reservation.Length != 0 && relocated < reservation.Address + reservation.Length &&
            reservation.Address < relocated + length &&
            Interlocked.Increment(ref _relocatedIntoPastAreaReservation) <= 8)
            Console.Error.WriteLine(
                $"[LOADER][WARN] Fixed guest mapping in the host's blocked window relocated into the title's own reservation: " +
                $"0x{requested:X} -> 0x{relocated:X} size=0x{length:X}; what it reserved above the window, " +
                $"[0x{reservation.Address:X}, 0x{reservation.Address + reservation.Length:X}), covers where the window's addresses are kept.");
        return relocated;
    }
    private static bool _titleBudgetActive;
    private static FlexibleBackingPool _flexibleBacking =
        new(GuestMemoryLayout.FlexibleOffset, GuestMemoryLayout.FlexibleBytes);
    private static IGuestBackedSpace? _backingOwner;
    private static int _prtMapWarning;
    private static int _staleOwnerWarning;
    private static int _registeredFreeRangeWarning;

    // A texture inside a PRT aperture is read and written where its tiles really are: a GPU address
    // inside macOS 27's blocked window is translated as the kernel translated the tiles' mappings.
    internal static bool TryReadPrtBacking(IGuestBackedSpace backing, ulong address, Span<byte> destination)
    {
        var size = (ulong)destination.Length;
        address = GuestVaHole.TranslateRange(address, size);
        lock (_memoryGate)
        {
            if (!ReferenceEquals(backing, _backingOwner) ||
                !KernelRuntimeCompatExports.ContainsPrtRange(address, size))
                return false;

            // Keep mappings stable while copying resident bytes and clearing reserved gaps.
            var pieces = new List<SparseReadPiece>();
            var filled = 0;
            foreach (var region in GetMappingSlices(address, size))
            {
                if (region.IsReserved)
                    continue;
                if (backing.IsBackedRange(region.Address, region.Length))
                {
                    AddSparsePieces(pieces, (int)(region.Address - address), (int)region.Length, ref filled);
                    continue;
                }

                var regionEnd = region.Address + region.Length;
                for (var chunk = region.Address; chunk < regionEnd;)
                {
                    var next = Math.Min(regionEnd, (chunk & ~(PrtResidencyProbeBytes - 1)) + PrtResidencyProbeBytes);
                    if (backing.IsBackedRange(chunk, next - chunk))
                        AddSparsePieces(pieces, (int)(chunk - address), (int)(next - chunk), ref filled);
                    chunk = next;
                }
            }

            AddSparsePieces(pieces, destination.Length, 0, ref filled);
            return TryRunSparsePieces(backing, address, destination, pieces);
        }
    }

    internal static bool IsPrtBacking(IGuestBackedSpace backing, ulong address, ulong size) =>
        ReferenceEquals(backing, Volatile.Read(ref _backingOwner)) && KernelRuntimeCompatExports.ContainsPrtRange(address, size);

    internal static bool TryGetPrtMappings(IGuestBackedSpace backing, ulong address, ulong size, List<GuestSpan> mapped)
    {
        lock (_memoryGate)
        {
            if (!IsPrtBacking(backing, address, size))
                return false;

            foreach (var region in GetMappingSlices(address, size))
            {
                if (!region.IsReserved)
                    mapped.Add(new GuestSpan(region.Address, region.Length));
            }

            return true;
        }
    }

    private const int SparseReadPieceBytes = 256 * 1024;
    private const int ParallelSparseReadBytes = 1024 * 1024;
    private static readonly ParallelOptions SparseReadOptions = new()
    {
        MaxDegreeOfParallelism = Math.Clamp(Environment.ProcessorCount / 4, 1, 4),
        TaskScheduler = SharpEmu.HLE.Host.HostWorkScheduler.Shared,
    };

    internal readonly record struct SparseReadPiece(int Offset, int Length, bool Backed);

    internal static void AddSparsePieces(List<SparseReadPiece> pieces, int begin, int length, ref int filled)
    {
        Split(pieces, filled, begin, backed: false);
        Split(pieces, begin, begin + length, backed: true);
        filled = begin + length;

        static void Split(List<SparseReadPiece> pieces, int from, int to, bool backed)
        {
            for (; from < to; from += SparseReadPieceBytes)
                pieces.Add(new SparseReadPiece(from, Math.Min(SparseReadPieceBytes, to - from), backed));
        }
    }

    // mayMiss: a piece may have been released since it was seen mapped, and the caller looks again (GuestReadContext.Released).
    internal static unsafe bool TryRunSparsePieces(
        IGuestBackedSpace backing, ulong address, Span<byte> destination, List<SparseReadPiece> pieces, bool mayMiss = false)
    {
        fixed (byte* pointer = destination)
        {
            if (destination.Length < ParallelSparseReadBytes)
            {
                foreach (var piece in pieces)
                {
                    if (!TryRunSparsePiece(backing, address, pointer, piece, mayMiss))
                        return false;
                }

                return true;
            }

            var target = (nint)pointer;
            return Parallel.For(0, pieces.Count, SparseReadOptions, (index, state) =>
            {
                if (!TryRunSparsePiece(backing, address, (byte*)target, pieces[index], mayMiss))
                    state.Stop();
            }).IsCompleted;
        }
    }

    private static unsafe bool TryRunSparsePiece(IGuestBackedSpace backing, ulong address, byte* destination, SparseReadPiece piece, bool mayMiss)
    {
        var target = new Span<byte>(destination + piece.Offset, piece.Length);
        if (piece.Backed)
        {
            using var released = mayMiss ? GuestReadContext.EnterReleased() : default;
            return backing.TryReadBacking(address + (ulong)piece.Offset, target);
        }

        target.Clear();
        return true;
    }

    private const ulong PrtResidencyProbeBytes = 0x4000;

    internal static bool TryWritePrtBacking(IGuestBackedSpace backing, ulong address, ReadOnlySpan<byte> source)
    {
        var size = (ulong)source.Length;
        address = GuestVaHole.TranslateRange(address, size);
        lock (_memoryGate)
        {
            if (!ReferenceEquals(backing, _backingOwner) ||
                !KernelRuntimeCompatExports.ContainsPrtRange(address, size))
                return false;

            var regions = GetMappingSlices(address, size);
            if (regions.Any(region => !region.IsReserved && !backing.IsBackedRange(region.Address, region.Length)))
                return false;

            foreach (var region in regions)
            {
                if (region.IsReserved)
                    continue;
                if (!backing.TryWriteBacking(region.Address, source.Slice((int)(region.Address - address), (int)region.Length)))
                    return false;
            }
            return true;
        }
    }

    // The title's budget from param.json (flexible size, page-table deductions, PS5 Pro extra) sets
    // the same direct/flexible accounting as ConfigureMemoryBudget (Budget.cs): the budget fields the
    // memory exports report, direct from offset 0, flexible at the top of the backing object, and
    // SHARPEMU_DIRECT_MEMORY_MB still overriding the direct size.
    public static void ConfigureTitleMemory(IGuestBackedSpace? owner, TitleMemoryBudget? budget)
    {
        RegisterMapTelemetry();
        if (owner == null || budget == null) return;
        lock (_memoryGate)
        {
            if ((_backingOwner != null && !ReferenceEquals(_backingOwner, owner)) ||
                _directAllocations.AvailableBytes != _directAllocations.Capacity || _flexibleBacking.Used != 0)
                throw new InvalidOperationException("The previous title's memory is still active.");
            var flexible = AlignUp(budget.Value.FlexibleBytes, OrbisPageSize);
            if (flexible == 0 || flexible >= GuestMemoryLayout.BackingBytes)
                throw new InvalidOperationException($"Title flexible memory 0x{flexible:X} does not fit the backing object.");
            var direct = budget.Value.DirectBytes;
            var overrideMegabytes = Environment.GetEnvironmentVariable(DirectMemoryOverrideVariable);
            if (ulong.TryParse(overrideMegabytes, out var megabytes) && megabytes != 0 && megabytes <= (ulong.MaxValue >> 20))
                direct = megabytes << 20;
            direct = Math.Min(direct, GuestMemoryLayout.BackingBytes - flexible) & ~(OrbisPageSize - 1);
            _backingOwner = owner;
            _titleBudgetActive = true;
            _directMemoryBudget = direct;
            _flexibleMemoryBudget = flexible;
            _directAllocations = new(direct);
            _flexibleBacking = new(GuestMemoryLayout.BackingBytes - flexible, flexible);
            Console.Error.WriteLine($"[LOADER] Memory budget: direct=0x{direct:X} flexible=0x{flexible:X} (title)");
        }
    }

    internal static FlexibleBackingPool SetFlexibleBackingForTests(FlexibleBackingPool pool)
    {
        lock (_memoryGate)
        {
            if (_flexibleBacking.Used != 0)
                throw new InvalidOperationException("Flexible mappings are still active.");
            var previous = _flexibleBacking;
            _flexibleBacking = pool;
            return previous;
        }
    }

    public static void ResetBackingMappings(IGuestBackedSpace? owner)
    {
        RunMappingTransaction(() =>
        {
            ResetBackingMappingsCore(owner);
            return 0;
        });
    }

    private static void ResetBackingMappingsCore(IGuestBackedSpace? owner)
    {
        lock (_memoryGate)
        {
            if (owner is null || !ReferenceEquals(owner, _backingOwner))
                return;
            foreach (var region in _mappedRegions.Values)
                GuestGpuMemoryHook.NoteUnmapped(region.Address, region.Length);
            _mappedRegions.Clear();
            _pastAreaReservation = default;
            Volatile.Write(ref _relocatedIntoPastAreaReservation, 0);
            _pastAreaReservationLogs = 0;
            _pastAreaRefusalLogs = 0;
            if (_titleBudgetActive)
            {
                // Back to the defaults ConfigureTitleMemory replaced (Budget.cs).
                _directMemoryBudget = DefaultDirectMemoryBytes;
                _flexibleMemoryBudget = DefaultFlexibleMemoryBytes;
                _directAllocations = new(DefaultDirectMemoryBytes);
                _flexibleBacking = new(GuestMemoryLayout.FlexibleOffset, GuestMemoryLayout.FlexibleBytes);
                _titleBudgetActive = false;
            }
            else
            {
                _directAllocations.Reset();
                _flexibleBacking.Reset();
            }
            ResetMemoryPoolLocked();
            ResetJitSharedMemoryLocked();
            _nextVirtualAddress = 0;
            _backingOwner = null;
        }
    }

    private static IGuestBackedSpace? ResolveBackingSpace(CpuContext ctx) => ResolveBackingSpace(ctx.Memory);

    private static IGuestBackedSpace? ResolveBackingSpace(ICpuMemory memory)
    {
        if (!KernelVirtualRangeAllocator.TryResolveAddressSpace(memory, out var addressSpace) ||
            addressSpace is not IGuestBackedSpace space)
            return null;
        if (_backingOwner is not null && !ReferenceEquals(_backingOwner, space))
        {
            // A guest call must not take the process down: the caller reports the failure.
            if (Interlocked.Exchange(ref _staleOwnerWarning, 1) == 0)
                Console.Error.WriteLine("[LOADER][WARN] A memory call used a new guest address space while the previous one is still active.");
            return null;
        }
        _backingOwner = space;
        return space;
    }

    private static bool TryDecodeMappedProtection(int value, out GuestPageProtection protection)
    {
        protection = GuestPageProtection.None;
        // CPU, GPU, AMPR and ACP bits are the whole sys/dmem.h set; AMPR/ACP-only access has
        // no CPU or GPU view to protect. GPU-only access stays host-readable: the GPU layers
        // read and write those pages through the host view.
        if ((value & ~0x3FF) != 0 || (value != 0 && (value & 0x37) == 0))
            return false;
        if ((value & (OrbisProtCpuRead | OrbisProtGpuRead)) != 0)
            protection |= GuestPageProtection.Read;
        if ((value & (OrbisProtCpuWrite | OrbisProtGpuWrite)) != 0)
            protection |= GuestPageProtection.Read | GuestPageProtection.Write;
        if ((value & OrbisProtCpuExec) != 0)
            protection |= GuestPageProtection.Execute;
        return true;
    }

    // Alignment is zero or a power of two; callers raise it to at least one 16 KiB page.
    private static bool IsValidMapRange(ulong length, ulong alignment) =>
        length != 0 && IsAligned(length, OrbisPageSize) && (alignment & (alignment - 1)) == 0;

    private static MappedRegion SliceMapping(MappedRegion region, ulong start, ulong end) => region with
    {
        Address = start,
        Length = end - start,
        DirectStart = region.IsDirect ? region.DirectStart + start - region.Address : 0,
        BackingOffset = region.IsBacked ? region.BackingOffset + start - region.Address : 0,
    };

    // Empty or reserved-only address space that no GPU-registered span reaches.
    internal static bool IsUntouchedByGpu(ulong address, ulong size)
    {
        if (size == 0 || ulong.MaxValue - address < size)
            return false;
        lock (_memoryGate)
        {
            foreach (var region in GetMappingSlices(address, size))
            {
                if (!region.IsReserved)
                    return false;
            }
        }

        return !GuestGpuMemoryHook.OverlapsRegistered(address, size);
    }

    /// <summary>
    /// Runs <paramref name="release"/> over a range the GPU side was just told to forget
    /// (<see cref="GuestGpuMemoryHook.NoteUnmapped(IReadOnlyList{GuestSpan})"/>), beside the GPU worker. What it leaves
    /// mapped, because it failed or the GPU was given the range again meanwhile, the GPU side knows again afterwards.
    /// </summary>
    internal static bool TryReleaseForgottenRange(ulong address, ulong size, Func<int> release)
    {
        lock (_memoryGate)
        {
            if (TryRunNewMappings(() => !GuestGpuMemoryHook.OverlapsRegistered(address, size), release, out var result) && result == 0)
                return true;
            RestoreGpuMappings(GetMappingSlices(address, size));
            return false;
        }
    }

    private static MappedRegion[] GetMappingSlices(ulong address, ulong size, bool clip = true)
    {
        var end = address + size;
        List<MappedRegion>? slices = null;
        foreach (var region in _mappedRegions.FromAddress(address))
        {
            if (region.Address >= end)
                break;
            if (address >= region.Address + region.Length)
                continue;
            (slices ??= []).Add(clip ? SliceMapping(region, Math.Max(address, region.Address),
                Math.Min(end, region.Address + region.Length)) : region);
        }
        return slices?.ToArray() ?? [];
    }

    // For a GPU read of [address, address + size) that is not mapped throughout (a buffer over a reserved range the title
    // maps in pieces): the mapped runs inside the range, and the address span the read can cover. The span joins the table
    // entries (mappings and reservations) that touch each other around the range, plus the unmapped gaps inside the range
    // itself. False when the range is mapped throughout, its first byte is not mapped, or the span exceeds the limit.
    internal static bool TryResolveSparseSpan(ulong address, ulong size, ulong limit, List<GuestSpan> mapped, out ulong begin, out ulong end)
    {
        mapped.Clear();
        begin = end = 0;
        if (size == 0 || size > ulong.MaxValue - address)
            return false;
        var requestEnd = address + size;
        lock (_memoryGate)
        {
            var slices = GetMappingSlices(address, size);
            if (slices.Length == 0 || slices[0].Address != address || slices[0].IsReserved)
                return false;
            if (MappingsCoverRange(slices, address, size) && slices.All(static region => !region.IsReserved))
                return false;

            foreach (var slice in slices)
            {
                if (slice.IsReserved)
                    continue;
                if (mapped.Count != 0 && mapped[^1].End == slice.Address)
                    mapped[^1] = new GuestSpan(mapped[^1].Address, mapped[^1].Size + slice.Length);
                else
                    mapped.Add(new GuestSpan(slice.Address, slice.Length));
            }

            if (!_mappedRegions.TryFindAtOrBelow(address, out var first))
                return false;
            begin = first.Address;
            while (begin != 0 && _mappedRegions.TryFindAtOrBelow(begin - 1, out var previous) &&
                   previous.Address + previous.Length == begin && requestEnd - previous.Address <= limit)
                begin = previous.Address;

            end = requestEnd;
            if (_mappedRegions.TryFindAtOrBelow(requestEnd - 1, out var last) && last.Address + last.Length > end)
                end = last.Address + last.Length;
            while (end - begin <= limit && _mappedRegions.TryGetValue(end, out var next) && next.Length != 0)
                end = next.Address + next.Length;
            return end - begin <= limit;
        }
    }

    private static bool MappingsCoverRange(MappedRegion[] regions, ulong address, ulong size)
    {
        var current = address;
        foreach (var region in regions)
        {
            if (region.Address != current)
                return false;
            current += region.Length;
        }
        return current == address + size;
    }

    // Mappings that follow each other without a gap, as one range each.
    private static List<(ulong Address, ulong Length)> MappedRuns(MappedRegion[] regions)
    {
        var runs = new List<(ulong Address, ulong Length)>();
        foreach (var region in regions)
        {
            if (runs.Count != 0 && runs[^1].Address + runs[^1].Length == region.Address)
                runs[^1] = (runs[^1].Address, runs[^1].Length + region.Length);
            else
                runs.Add((region.Address, region.Length));
        }
        return runs;
    }

    private static void RemoveMappingLocked(ulong address, ulong size)
    {
        using var removalProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelMappingRemoval);
        ReplaceMappedRegionRangeLocked(new MappedRegion(address, size, 0, false, false, 0, IsReserved: true));
        using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelMappingTreeRemoval))
            _mappedRegions.Remove(address);
    }

    private static void RestoreViews(IGuestBackedSpace space, IReadOnlyList<MappedRegion> regions)
    {
        for (var index = regions.Count - 1; index >= 0; index--)
        {
            var region = regions[index];
            if (!TryDecodeMappedProtection(region.Protection, out var protection) ||
                !space.TryMapBacked(region.Address, region.Length, region.BackingOffset, protection, out _))
                SharpEmu.Logging.ConsoleFileMirror.FailFast("Cannot restore a guest backing view.");
        }
    }

    private static void RestoreGpuMappings(IEnumerable<MappedRegion> regions)
    {
        foreach (var region in regions)
            if (!region.IsReserved && TryDecodeMappedProtection(region.Protection, out var mode))
                GuestGpuMemoryHook.NoteMapped(region.Address, region.Length, mode);
    }

    private static bool TryUnmapViews(IGuestBackedSpace space, MappedRegion[] regions)
    {
        using var viewsProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelUnmapViews);
        var removed = new List<MappedRegion>();
        using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelUnmapValidation))
        {
            foreach (var region in regions)
            {
                if (region.IsReserved)
                    continue;
                if (!region.IsBacked || !space.IsBackedView(region.Address))
                    return false;
            }
        }
        var notifyStarted = SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelUnmapGpuNotification))
        {
            foreach (var region in regions)
            {
                if (_directMappingTransaction) UnregisterFreeRange(region.Address, region.Length);
                else GuestGpuMemoryHook.NoteUnmapped(region.Address, region.Length);
            }
        }
        if (notifyStarted != 0)
            SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NotePhase(
                SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.MappingPhase.UnmapGpuNotify,
                System.Diagnostics.Stopwatch.GetTimestamp() - notifyStarted);
        // Mappings that follow each other go in one host call: their views (one view may hold several mappings, see
        // TryMapDirectGroup) are then each unmapped once instead of cut once per mapping.
        for (var index = 0; index < regions.Length;)
        {
            if (regions[index].IsReserved)
            {
                index++;
                continue;
            }
            var first = index;
            var end = regions[index].Address + regions[index].Length;
            while (++index < regions.Length && !regions[index].IsReserved && regions[index].Address == end)
                end += regions[index].Length;
            bool unmapped;
            var backingStarted = SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelUnmapBackingCall))
                unmapped = space.TryUnmapBacked(regions[first].Address, end - regions[first].Address);
            if (backingStarted != 0)
                SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NotePhase(
                    SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.MappingPhase.UnmapBacking,
                    System.Diagnostics.Stopwatch.GetTimestamp() - backingStarted);
            if (!unmapped)
            {
                using var rollbackProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelUnmapRollback);
                RestoreViews(space, removed);
                RestoreGpuMappings(regions);
                return false;
            }
            for (var part = first; part < index; part++)
                removed.Add(regions[part]);
        }
        return true;
    }

    // Clears [address, address + size) for a fixed mapping. NO_OVERWRITE refuses only live
    // mappings: a reserved range is free to map into. The replaced slices come back, still
    // owning their backing: the caller hands it back with CommitReplacedLocked once the new
    // mapping stands, or puts the slices back with RestoreReplacedLocked when it fails.
    private static bool TryReplaceWithHole(IGuestBackedSpace space, ulong address, ulong size, bool noOverwrite,
        out MappedRegion[] replaced)
    {
        replaced = [];
        var regions = GetMappingSlices(address, size);
        if (noOverwrite && regions.Any(region => !region.IsReserved))
            return false;
        if (MappingsCoverRange(regions, address, size) && regions.All(region => region.IsReserved))
        {
            if (!space.TryHoldRange(address, size))
                return false;
            UnregisterFreeRange(address, size);
            replaced = regions;
            return true;
        }
        if (!TryUnmapViews(space, regions))
            return false;
        if (!space.TryHoldRange(address, size))
        {
            RestoreViews(space, regions.Where(region => !region.IsReserved).ToArray());
            RestoreGpuMappings(regions);
            return false;
        }
        ReplaceMappedRegionRangeLocked(new MappedRegion(address, size, 0, false, false, 0, IsReserved: true));
        replaced = regions;
        return true;
    }

    private static void CommitReplacedLocked(MappedRegion[] replaced, bool releaseToHost = true)
    {
        foreach (var region in replaced)
            ReleaseBackingOwnershipLocked(region, releaseToHost);
    }

    // After a replacement that gave up its old backing before the new mapping stood
    // (releaseToHost: false, so a failure could still restore the old bytes): the old flexible
    // bytes the new mapping did not take go to the host now.
    private static void ReleaseReplacedFlexibleLocked(MappedRegion[] replaced)
    {
        foreach (var region in replaced)
            if (region.IsFlexible && !region.IsReserved)
                ReleaseFreedBackingLocked(region.BackingOffset, region.Length,
                    _flexibleBacking.FreeRangeContaining(region.BackingOffset));
    }

    // Unmapped pages hand their backing back to whoever lent it, and the host gets the whole
    // chunks of it that are now free (a chunked guest backing; nothing otherwise).
    private static void ReleaseBackingOwnershipLocked(MappedRegion region, bool releaseToHost = true)
    {
        if (region.IsReserved)
            return;
        if (region.IsFlexible)
        {
            foreach (var (offset, size) in _flexibleBacking.Release(region.Address, region.Length))
                if (releaseToHost)
                    ReleaseFreedBackingLocked(offset, size, _flexibleBacking.FreeRangeContaining(offset));
        }
        else if (region.IsPooled)
        {
            ReturnPoolPagesLocked(region.BackingOffset, region.Length);
            if (releaseToHost)
                ReleaseFreedBackingLocked(region.BackingOffset, region.Length,
                    PoolFreeRangeContainingLocked(region.BackingOffset));
        }
    }

    // [start, start + length) just became free inside freeRun, the whole free range holding it.
    // Every chunk of the backing that the freed bytes touch and that lies wholly inside the free
    // range goes back to the host, so a chunk only partly freed now is released by whichever
    // later free completes it. The PS5 leaves released memory's contents undefined (a fresh
    // allocation is not promised zero, and dmem zeroing is an open question), and a released
    // chunk reads zero, which is one such value.
    private static void ReleaseFreedBackingLocked(ulong start, ulong length, (ulong Start, ulong Length) freeRun)
    {
        if (_backingOwner is not { } space || length == 0 || freeRun.Length == 0)
            return;
        var chunk = space.BackingChunkBytes;
        if (chunk == 0)
            return;
        var first = Math.Max(freeRun.Start, start - start % chunk);
        var last = Math.Min(freeRun.Start + freeRun.Length, AlignUp(start + length, chunk));
        first = AlignUp(first, chunk);
        last -= last % chunk;
        if (first < last)
            _ = space.TryReleaseBacking(first, last - first);
    }

    // Undoes TryReplaceWithHole after the new mapping failed: the views, GPU registration,
    // backing ownership and table records come back as they were.
    private static void RestoreReplacedLocked(IGuestBackedSpace space, ulong address, ulong size, MappedRegion[] replaced,
        bool ownershipReleased = false)
    {
        if (replaced.Length == 0)
        {
            RemoveMappingLocked(address, size);
            return;
        }
        if (MappingsCoverRange(replaced, address, size) && replaced.All(region => region.IsReserved))
            return;
        var backed = replaced.Where(region => region.IsBacked).ToArray();
        if (ownershipReleased)
            foreach (var region in backed)
                ReclaimBackingOwnershipLocked(region);
        RestoreViews(space, backed);
        RestoreGpuMappings(replaced);
        RemoveMappingLocked(address, size);
        foreach (var region in replaced)
            ReplaceMappedRegionRangeLocked(region);
    }

    private static void ReclaimBackingOwnershipLocked(MappedRegion region)
    {
        if (region.IsFlexible && !_flexibleBacking.TryReclaim(region.Address, region.Length, region.BackingOffset))
            SharpEmu.Logging.ConsoleFileMirror.FailFast("Cannot restore flexible backing ownership.");
        if (region.IsPooled && !region.IsReserved && !TryTakePoolPagesLocked(region.BackingOffset, region.Length))
            SharpEmu.Logging.ConsoleFileMirror.FailFast("Cannot restore memory pool ownership.");
    }

    // Free and reserved ranges are never registered with the GPU, and unregistering hands the GPU
    // worker a request to wait for. A direct transaction holds the mapping lock that GPU reads take,
    // so waiting there would deadlock; it relies on this range having nothing to unregister.
    private static void UnregisterFreeRange(ulong address, ulong size)
    {
        if (!GuestGpuMemoryHook.OverlapsRegistered(address, size))
            return;
        if (_directMappingTransaction)
        {
            // RunMappingTransaction rechecks the range under the mapping lock before it runs a
            // transaction off the GPU worker, so this is a stale registration; waiting here
            // would deadlock, and a guest call must not throw.
            if (Interlocked.Exchange(ref _registeredFreeRangeWarning, 1) == 0)
                Console.Error.WriteLine(
                    $"[LOADER][WARN] A free guest range is still registered with the GPU: address=0x{address:X16} size=0x{size:X}.");
            return;
        }
        GuestGpuMemoryHook.NoteUnmapped(address, size);
    }

    private static bool TrySelectBackingAddress(IGuestBackedSpace space, ulong requested, ulong length,
        ulong alignment, ulong flags, out ulong address, bool reuseReservation = true, ulong searchBase = 0)
    {
        if (!TrySelectReplacingBackingAddress(space, requested, length, alignment, flags, out address, out var replaced,
                reuseReservation, searchBase))
            return false;
        CommitReplacedLocked(replaced);
        return true;
    }

    // The fixed path also reports the slices it replaced, for RestoreReplacedLocked.
    private static bool TrySelectReplacingBackingAddress(IGuestBackedSpace space, ulong requested, ulong length,
        ulong alignment, ulong flags, out ulong address, out MappedRegion[] replaced, bool reuseReservation = true,
        ulong searchBase = 0, bool windowHint = true)
    {
        using var selectionProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.MappingAddressSelection);
        address = 0;
        replaced = [];
        if ((flags & OrbisKernelMapFixed) != 0)
        {
            // The host cannot place anything in its blocked window. With translation it does not have
            // to (GuestVaHole.Translates). Otherwise callers move a request that lies wholly inside it
            // (GuestVaHole.Relocates), so what still overlaps here straddles its edge or comes with
            // relocation off: fail before it touches any state.
            if (GuestVaHole.IsFixedRequestBlocked(requested, length))
                return false;
            if (!TryReplaceWithHole(space, requested, length, (flags & OrbisKernelMapNoOverwrite) != 0, out replaced))
            {
                if (requested >= GuestMemoryLayout.UserAreaStart && requested < ApplicationAreaEnd &&
                    Interlocked.Exchange(ref _prtMapWarning, 1) == 0)
                    Console.Error.WriteLine(
                        $"[LOADER][WARN] Shared mapping cannot replace the reserved aperture: address=0x{requested:X16} size=0x{length:X} flags=0x{flags:X} " +
                        $"regions=[{string.Join(",", GetMappingSlices(requested, length).Select(region => $"0x{region.Address:X}+0x{region.Length:X}:{(region.IsReserved ? "reserved" : region.IsDirect ? "direct" : region.IsFlexible ? "flexible" : "other")}:backed={space.IsBackedView(region.Address)}"))}].");
                return false;
            }
            address = requested;
            return true;
        }
        if (windowHint && TryGrantWindowHint(space, requested, length, alignment, reuseReservation, out replaced))
        {
            address = requested;
            return true;
        }
        // Kernel-chosen placements stay out of the window's shadow, where a relocated fixed
        // request would land on them; only a search that found no other room goes in. A hint
        // that starts in the shadow (inside a reservation the title made there) is honoured.
        var avoidShadow = requested == 0 || !GuestVaHole.OverlapsShadow(requested, 1);
        if (TrySearchBackingAddress(space, requested, length, alignment, reuseReservation, avoidShadow, searchBase, out address))
            return true;
        if (avoidShadow && GuestVaHole.HasSearchExclusion &&
            TrySearchBackingAddress(space, requested, length, alignment, reuseReservation, avoidShadow: false, searchBase, out address))
            return true;
        // Last, and only for a title whose reservation extended the area (_pastAreaReservation):
        // the part of the area past the console's end. A title that made no such reservation is
        // never handed an address the console could not have returned.
        return _pastAreaReservation.Length != 0 && GuestVaHole.BlocksFixed &&
            TrySearchBackingAddress(space, requested, length, alignment, reuseReservation, avoidShadow, searchBase, out address,
                pastConsoleArea: true);
    }

    // The search goes around the window (GuestVaHole), so a hint that names a free place in it is served here: held
    // like a fixed request that replaces nothing but a reservation of the title's own. False leaves it to the search,
    // as for a hint across an edge of the window, whose bytes would be in two places.
    private static bool TryGrantWindowHint(IGuestBackedSpace space, ulong requested, ulong length, ulong alignment,
        bool reuseReservation, out MappedRegion[] replaced)
    {
        replaced = [];
        if (requested == 0 || !GuestVaHole.GrantsMappingHint || !GuestVaHole.Overlaps(requested, length) ||
            requested % alignment != 0 || length > UserAddressLimit || requested > UserAddressLimit - length ||
            !GuestAddressWindow.IsContiguous(requested, length))
            return false;
        var regions = GetMappingSlices(requested, length);
        if (regions.Length != 0 && !(reuseReservation && regions.All(region => region.IsReserved) &&
                MappingsCoverRange(regions, requested, length)))
            return false;
        if (!TryReplaceWithHole(space, requested, length, noOverwrite: true, out replaced))
            return false;
        GuestVaHole.NoteGrantedHint(requested, length);
        return true;
    }

    private static bool TrySearchBackingAddress(IGuestBackedSpace space, ulong requested, ulong length,
        ulong alignment, bool reuseReservation, bool avoidShadow, ulong searchBase, out ulong address,
        bool pastConsoleArea = false)
    {
        address = 0;
        var desired = requested != 0 ? requested : searchBase != 0 ? searchBase : DefaultMapSearchBase;
        while (true)
        {
            desired = GuestVaHole.SkipForSearch(desired, length, avoidShadow);
            // Past the exclusion is past the user range: no room while avoiding it, so the caller searches again
            // without avoiding it instead of handing out an address the GPU cannot express.
            if (avoidShadow && GuestVaHole.HasSearchExclusion && desired >= GuestVaHole.UserRangeEnd && requested < GuestVaHole.UserRangeEnd)
                return false;
            var hintedRegions = reuseReservation && desired == requested && requested != 0
                ? GetMappingSlices(requested, length) : [];
            var reusableHint = hintedRegions.Length != 0 && requested % alignment == 0 &&
                MappingsCoverRange(hintedRegions, requested, length) && hintedRegions.All(region => region.IsReserved);
            if (!reusableHint)
                desired = FindAvailableMappingAddress(desired, length, alignment);
            if (desired == 0)
                return false;
            if (GuestVaHole.SkipForSearch(desired, length, avoidShadow) != desired)
            {
                desired = GuestVaHole.SkipForSearch(desired, length, avoidShadow);
                continue;
            }
            // On Windows, search lower addresses before using the startup data reservation.
            var held = pastConsoleArea
                ? space.TryHoldAvailableRangePastConsoleArea(desired, length, alignment, out address)
                : requested == 0 && !OperatingSystem.IsWindows()
                ? space.TryHoldAvailableRange(desired, length, alignment, out address)
                : space.TryHoldRangeAtOrAbove(desired, length, alignment, out address);
            if (!held)
                return false;
            var overlap = GetMappingSlices(address, length, clip: false);
            if (overlap.Length == 0 || (reuseReservation && address == requested &&
                MappingsCoverRange(GetMappingSlices(address, length), address, length) && overlap.All(region => region.IsReserved)))
                break;
            // Skip the complete reservation, not only the requested slice.
            desired = overlap[^1].Address + overlap[^1].Length;
        }
        if (address == 0)
            return false;
        UnregisterFreeRange(address, length);
        return true;
    }

    // Skip kernel reservations before asking the host to reserve a candidate.
    private static ulong FindAvailableMappingAddress(ulong desired, ulong length, ulong alignment)
    {
        if (_mappedRegions.TryFindAvailableAddress(desired, length, alignment, out var available))
            return available;
        var padding = (alignment - desired % alignment) % alignment;
        if (padding > ulong.MaxValue - desired)
            return 0;
        var candidate = desired + padding;
        foreach (var region in _mappedRegions.FromAddress(candidate))
        {
            if (length > ulong.MaxValue - candidate)
                return 0;
            if (region.Address >= candidate + length)
                break;
            var regionEnd = region.Address + region.Length;
            if (regionEnd <= candidate)
                continue;
            padding = (alignment - regionEnd % alignment) % alignment;
            if (padding > ulong.MaxValue - regionEnd)
                return 0;
            candidate = regionEnd + padding;
        }
        return length <= ulong.MaxValue - candidate ? candidate : 0;
    }

    internal static int ReserveBackingRange(CpuContext ctx, ulong pointer, ulong length, ulong flags, ulong alignment)
        => NoteMemoryCallAt(ctx, "sceKernelReserveVirtualRange", 4, RunMappingTransaction(
            () => ReserveBackingRangeCore(ctx, pointer, length, flags, alignment),
            () => (flags & OrbisKernelMapFixed) == 0 ||
                (ctx.TryReadUInt64(pointer, out var requested) &&
                    IsUntouchedByGpu(GuestVaHole.TranslateRange(requested, length), length))), pointer);

    internal static bool TryReserveDriverMemory(ICpuMemory memory, ulong length, ulong alignment, out ulong address)
    {
        var reserved = 0UL;
        var result = RunMappingTransaction(() =>
        {
            if (!IsValidMapRange(length, alignment))
                return MemoryInvalidArgument;
            lock (_memoryGate)
            {
                var space = ResolveBackingSpace(memory);
                if (space is null || !TrySelectBackingAddress(space, 0, length,
                        alignment == 0 ? OrbisPageSize : alignment, 0, out reserved, reuseReservation: false))
                    return MemoryNoSpace;
                ReplaceMappedRegionRangeLocked(new MappedRegion(reserved, length, 0, false, false, 0, IsReserved: true));
                return 0;
            }
        }, static () => true);
        address = result == 0 ? reserved : 0;
        return result == 0;
    }

    // A batch wraps its entries in one transaction, so the entries must not hand off again.
    [ThreadStatic]
    private static bool _insideMappingTransaction;

    // Set while a transaction runs on the guest thread instead of the GPU worker.
    [ThreadStatic]
    private static bool _directMappingTransaction;

    // Hold the mapping ledger across both the check and application. A competing fixed map
    // must not turn a fresh commitment into an unmap while the caller holds its allocator lock.
    internal static bool TryRunNewMappings(Func<bool> onlyAdds, Func<int> apply, out int result)
    {
        lock (_memoryGate)
        {
            if (onlyAdds())
            {
                result = _insideMappingTransaction ? apply() : RunDirectMappingTransaction(apply);
                return true;
            }
        }
        result = default;
        return false;
    }

    private static int RunDirectMappingTransaction(Func<int> apply)
    {
        _insideMappingTransaction = _directMappingTransaction = true;
        try { return apply(); }
        finally { _insideMappingTransaction = _directMappingTransaction = false; }
    }

    internal static int RunMappingTransaction(Func<int> transaction, Func<bool>? onlyAddsOutsideGpuMemory = null,
        Func<GuestGpuMemory, bool>? onlyUncachedUnmaps = null)
    {
        // A nested transaction (a batch entry) runs inside its batch's: the batch already holds
        // the mapping lock when it runs on the guest thread, so this test comes first.
        if (_insideMappingTransaction)
            return transaction();
        // GPU handoff must precede locks needed by image and buffer reads.
        if (Monitor.IsEntered(_memoryGate))
            throw new InvalidOperationException("Cannot start a mapping transaction while holding the mapping lock.");
        if (GuestGpuMemoryHook.Current is not { } memory)
            return transaction();

        // A transaction that only places new mappings in address space the GPU has never been given
        // (kernel-chosen placements, or empty/reserved ranges outside every registered span) cannot
        // race a GPU read and unregisters nothing. It runs here instead of queueing behind the GPU
        // worker, which during loading is busy compiling pipelines: Demon's Souls spent seconds per
        // reservation waiting for a queue slot while the change itself took a millisecond.
        // Another guest thread can map (and register with the GPU) the range between a check made
        // outside the mapping lock and the transaction, and the GPU would then hold a range the
        // transaction replaces. Every kernel mapping registers under this lock, so TryRunNewMappings
        // holds it across both; when the check fails the change goes through the GPU worker like any
        // other.
        if (onlyAddsOutsideGpuMemory is not null && TryRunNewMappings(onlyAddsOutsideGpuMemory, transaction, out var direct))
            return direct;

        var result = MemoryFault;
        var changeStarted = SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        _workerMappingChangesOnThread++;
        memory.RunMappingChange(() =>
        {
            _insideMappingTransaction = true;
            var bodyStarted = SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            try
            {
                result = transaction();
            }
            finally
            {
                _insideMappingTransaction = false;
                if (bodyStarted != 0)
                    SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NotePhase(
                        SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.MappingPhase.ChangeBody,
                        System.Diagnostics.Stopwatch.GetTimestamp() - bodyStarted);
            }
        }, onlyUncachedUnmaps);
        if (SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled)
            SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NoteMappingChange(System.Diagnostics.Stopwatch.GetTimestamp() - changeStarted);
        return result;
    }

    // Mapping changes this thread sent through the GPU worker (TransportPathStats tells a batch's path by it).
    [ThreadStatic]
    private static long _workerMappingChangesOnThread;

    // A memory pool passes the requested address by value and tags the reservation as pooled.
    private static int ReserveBackingRangeCore(CpuContext ctx, ulong pointer, ulong length, ulong flags, ulong alignment,
        ulong? requestedAddress = null, MappingTraits traits = MappingTraits.None)
    {
        if (pointer == 0 || !IsValidMapRange(length, alignment))
            return MemoryInvalidArgument;
        var requested = requestedAddress ?? 0;
        if (requestedAddress is null && !ctx.TryReadUInt64(pointer, out requested))
        {
            Console.Error.WriteLine($"[LOADER][WARN] reserve_virtual pointer read failed pointer=0x{pointer:X16} size=0x{length:X}");
            return MemoryFault;
        }
        alignment = Math.Max(alignment, OrbisPageSize);
        if ((flags & OrbisKernelMapFixed) != 0)
            requested = RelocateFixedRequest(requested, length);
        if ((flags & OrbisKernelMapFixed) != 0 &&
            (requested == 0 || !IsAligned(requested, OrbisPageSize) || requested > ulong.MaxValue - length))
            return MemoryInvalidArgument;
        // Probe the result slot first, so a fault leaves no reservation behind.
        if (!ctx.TryWriteUInt64(pointer, requested))
            return MemoryFault;
        lock (_memoryGate)
        {
            var space = ResolveBackingSpace(ctx);
            var address = 0UL;
            var sparseSelected = (flags & OrbisKernelMapFixed) == 0 &&
                TrySelectSparseReservationAddress(requested, length, alignment, flags,
                    pastConsoleArea: ctx.TargetGeneration == Generation.Gen5, out address);
            var selected = sparseSelected;
            var replaced = Array.Empty<MappedRegion>();
            if (!selected && space is not null)
            {
                selected = TrySelectReplacingBackingAddress(space, requested, length, alignment, flags,
                    out address, out replaced, reuseReservation: false, searchBase: GuestPlacementBase(ctx),
                    windowHint: false);
            }

            // A sparse reservation is only a guest mapping-table entry and
            // intentionally does not need a host backing space yet. The host
            // range is acquired later when a subrange is committed or mapped.
            if (!selected || (!sparseSelected && space is null))
            {
                Console.Error.WriteLine($"[LOADER][WARN] reserve_virtual address selection failed requested=0x{requested:X16} size=0x{length:X} sparse={sparseSelected} backing={space is not null}");
                return MemoryNoSpace;
            }
            if (ShouldTraceDirectMemory())
                Console.Error.WriteLine($"[LOADER][TRACE] reserve_virtual selected address=0x{address:X16} requested=0x{requested:X16} size=0x{length:X} sparse={sparseSelected}");
            if (!ctx.TryWriteUInt64(pointer, address))
            {
                Console.Error.WriteLine($"[LOADER][WARN] reserve_virtual pointer write failed pointer=0x{pointer:X16} address=0x{address:X16}");
                if (!sparseSelected)
                    RestoreReplacedLocked(space!, address, length, replaced);
                return MemoryFault;
            }
            CommitReplacedLocked(replaced);
            ReplaceMappedRegionRangeLocked(new MappedRegion(address, length, 0, false, false, 0, IsReserved: true,
                Traits: traits));
            if (sparseSelected && address > UserAddressLimit - length)
            {
                var first = _pastAreaReservation.Length == 0;
                var spanStart = first ? address : Math.Min(_pastAreaReservation.Address, address);
                var spanEnd = first ? address + length
                    : Math.Max(_pastAreaReservation.Address + _pastAreaReservation.Length, address + length);
                _pastAreaReservation = (spanStart, spanEnd - spanStart);
                if (_pastAreaReservationLogs++ < 8)
                    Console.Error.WriteLine(
                        $"[LOADER][INFO] Virtual range reserved past the PS5 application area: 0x{address:X}+0x{length:X} for hint 0x{requested:X}; " +
                        $"the host blocks [0x{GuestVaHole.Start:X}, 0x{GuestVaHole.End:X})" +
                        (first
                            ? $" and the range does not fit below 0x{UserAddressLimit:X} above it. The area ends at 0x{GuestVaHole.ExtendedAreaEnd:X} for this title from here on."
                            : $" and the area already ends at 0x{GuestVaHole.ExtendedAreaEnd:X} for this title."));
            }
            if (ShouldTraceDirectMemory())
                Console.Error.WriteLine($"[LOADER][TRACE] reserve_virtual address=0x{address:X} requested=0x{requested:X} size=0x{length:X} flags=0x{flags:X}");
            return 0;
        }
    }

    // Keep very large virtual reservations in the guest mapping table without
    // requiring one equally large host placeholder. Actual backed mappings still
    // reserve their individual host ranges when they are committed below this
    // reservation. Fixed reservations never take this path: they must preserve
    // the exact host address semantics of the original request.
    private static bool TrySelectSparseReservationAddress(
        ulong requested,
        ulong length,
        ulong alignment,
        ulong flags,
        bool pastConsoleArea,
        out ulong address)
    {
        address = 0;
        if ((flags & OrbisKernelMapFixed) != 0 || length < SparseReservationThreshold ||
            length > UserAddressLimit || alignment == 0)
        {
            return false;
        }

        if (GuestVaHole.GrantsReservationHint && GuestVaHole.Overlaps(requested, length) && TryGrantSparseHint(requested, length, alignment))
        {
            address = requested;
            return true;
        }
        if (TrySelectSparseReservationAddress(requested, length, alignment, UserAddressLimit, out address))
            return true;
        // A host that blocks the window cannot serve the range at its hint (below), and what is left
        // of the area above the window can be too small for it: Unreal reserves 0xC0_0000_0000 in one
        // piece. The area then keeps the console's size and ends that much higher
        // (GuestVaHole.ExtendedAreaEnd), and the range is placed in it. Only for a range that large,
        // or once the area has been extended for one: a range the console's area could hold and that
        // merely found it occupied is refused as before. Not for a Gen4 title: its GPU descriptors
        // hold 40-bit addresses, and the range would pass them.
        var tooLargeForTheAreaLeft = AlignUp(SparseReservationBase, alignment) > UserAddressLimit - length;
        if (!GuestVaHole.BlocksFixed || (!tooLargeForTheAreaLeft && _pastAreaReservation.Length == 0) ||
            !TrySelectSparseReservationAddress(requested, length, alignment, GuestVaHole.ExtendedAreaEnd, out var extended))
            return false;
        if (!pastConsoleArea)
        {
            if (_pastAreaRefusalLogs++ < 8)
                Console.Error.WriteLine(
                    $"[LOADER][WARN] reserve_virtual refused: 0x{length:X} bytes for hint 0x{requested:X} fit only past the application area " +
                    $"(the host blocks [0x{GuestVaHole.Start:X}, 0x{GuestVaHole.End:X})), and a Gen4 title cannot be given addresses there.");
            return false;
        }
        address = extended;
        return true;
    }

    // SHARPEMU_VA_WINDOW_GRANT_HINT: the hint itself, as the console would give it, when it is free.
    private static bool TryGrantSparseHint(ulong requested, ulong length, ulong alignment)
    {
        if (requested < GuestMemoryLayout.UserAreaStart || requested % alignment != 0 || requested > UserAddressLimit - length ||
            GetMappingSlices(requested, length).Length != 0)
            return false;
        Console.Error.WriteLine(
            $"[LOADER][INFO] Virtual range reserved at its hint inside the host's blocked window: 0x{requested:X}+0x{length:X} (SHARPEMU_VA_WINDOW_GRANT_HINT=1).");
        return true;
    }

    // One pass of the selection, inside [SparseReservationBase, areaEnd).
    private static bool TrySelectSparseReservationAddress(ulong requested, ulong length, ulong alignment,
        ulong areaEnd, out ulong address)
    {
        address = 0;
        var candidate = requested == 0
            ? SparseReservationBase
            : Math.Max(requested, SparseReservationBase);
        candidate = AlignUp(candidate, alignment);
        if (candidate == 0)
        {
            return false;
        }

        // The requested address is a hint for a non-fixed reservation. If the
        // hint is too high to contain the complete range, restart from the
        // sparse aperture instead of treating the hint as a lower bound.
        if (candidate > areaEnd - length)
        {
            candidate = AlignUp(SparseReservationBase, alignment);
            // A range too large for the aperture can only live at the guest's own hint, on a host
            // that can map there. One that blocks the window cannot: the title maps inside its
            // reservation at fixed addresses it derives from the base it is given, and the ones in
            // the window would be refused or served somewhere else (GuestVaHole.Relocates) while
            // the title writes where it was told. There the range stays above the window.
            if (candidate > areaEnd - length && !GuestVaHole.BlocksFixed)
                candidate = AlignUp(requested, alignment);
            if (candidate == 0 || candidate > areaEnd - length)
                return false;
        }

        foreach (var region in _mappedRegions.Values)
        {
            if (region.Address >= candidate + length)
            {
                break;
            }

            var regionEnd = region.Address + region.Length;
            if (regionEnd <= candidate)
            {
                continue;
            }

            candidate = AlignUp(regionEnd, alignment);
            if (candidate == 0 || candidate > areaEnd - length)
            {
                return false;
            }
        }

        if (candidate == 0 || candidate > areaEnd - length ||
            _mappedRegions.Values.Any(region =>
                region.Address < candidate + length && candidate < region.Address + region.Length))
        {
            return false;
        }

        address = candidate;
        return true;
    }

    private static bool HasPhysicalSpan(ulong start, ulong length)
        => _directAllocations.ContainsAllocatedRange(start, length);

    private static bool TryReleaseDirectMemoryRangeLocked(CpuContext ctx, ulong start, ulong length)
    {
        using var releaseProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelDirectRelease);
        if (!HasPhysicalSpan(start, length))
            return false;
        var end = start + length;
        MappedRegion[] aliases;
        using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.DirectReleaseAliasSearch))
        {
            aliases = _mappedRegions.FindDirectOverlaps(start, length)
                .Select(region => SliceMapping(region,
                    region.Address + Math.Max(start, region.DirectStart) - region.DirectStart,
                    region.Address + Math.Min(end, region.DirectStart + region.Length) - region.DirectStart)).ToArray();
        }
        if (aliases.Length != 0)
        {
            var space = ResolveBackingSpace(ctx);
            if (space is null || !TryUnmapViews(space, aliases))
                return false;
        }
        foreach (var alias in aliases)
        {
            RemoveMappingLocked(alias.Address, alias.Length);
        }
        using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.DirectAllocationRelease))
            _directAllocations.ReleaseRange(start, length);
        ReleaseFreedBackingLocked(start, length, _directAllocations.FreeRangeContaining(start));
        return true;
    }

    private static int ProtectMappedRange(CpuContext ctx, ulong address, ulong length, int protection, int? memoryType = null)
    {
        address = GuestVaHole.TranslateRange(address, length);
        if (GuestGpuMemoryHook.Traces(address, length))
            GuestGpuMemoryHook.Trace(address, length, $"kernel-protect raw=0x{protection:X}");
        if (address == 0 || length == 0 || !TryDecodeMappedProtection(protection, out var mode) ||
            !TryNormalizeProtectRange(address, length, out var start, out var size))
            return MemoryInvalidArgument;
        lock (_memoryGate)
        {
            var regions = GetMappingSlices(start, size);
            var backed = regions.Any(region => region.IsBacked);
            if (backed)
            {
                start = address & ~(OrbisPageSize - 1);
                if (length > ulong.MaxValue - (address - start) - (OrbisPageSize - 1))
                    return MemoryInvalidArgument;
                size = AlignUp(length + address - start, OrbisPageSize);
                regions = GetMappingSlices(start, size);
                if (regions.Any(region => region.IsReserved) ||
                    !KernelVirtualRangeAllocator.TryResolveAddressSpace(ctx.Memory, out var space))
                    return MemoryAccessDenied;
                // Pages nobody mapped are skipped, as FreeBSD's vm_map_protect skips them.
                var runs = MappedRuns(regions);
                if ((mode & GuestPageProtection.Execute) != 0 && runs.Any(run => !space.TryAllowExecute(run.Address, run.Length)))
                    return MemoryAccessDenied;
                foreach (var run in runs)
                {
                    if (!GuestGpuMemoryHook.NoteProtected(run.Address, run.Length, mode) && !space.TryProtect(run.Address, run.Length, mode))
                        return MemoryAccessDenied;
                    _ = TryApplyMappedRegionProtectionLocked(run.Address, run.Length, protection, memoryType);
                }
                return 0;
            }
            else if (!GuestGpuMemoryHook.NoteProtected(start, size, mode) && !TryProtectHostRange(start, size, protection))
                return unchecked((int)0x80020002);
            _ = TryApplyMappedRegionProtectionLocked(start, size, protection, memoryType);
            return 0;
        }
    }
}
