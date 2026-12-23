// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Host.MacOS;

/// <summary>
/// macOS virtual memory backend implemented over mmap/mprotect/munmap plus
/// mach_vm_allocate, with a shadow region table that answers VirtualQuery-style
/// questions and tracks page protections.
/// Darwin anonymous mappings are demand-paged by the kernel, so Win32
/// "reserve-only" regions are mapped as committed memory directly and
/// commit requests become protection changes.
/// </summary>
internal sealed unsafe partial class MacHostMemory : IHostMemoryRaw
{
    public MacHostMemory() => MacMappedCopyState.Initialize();

    internal static bool IsNativeMappingGateHeld => Darwin.IsMappingGateHeld;

    public bool CanEmitOrdinaryWriteDiagnostic =>
        !Monitor.IsEntered(HostViewRegions.Gate) && !IsNativeMappingGateHeld;

    private const uint MEM_COMMIT = 0x1000;
    private const uint MEM_RESERVE = 0x2000;
    private const uint MEM_RELEASE = 0x8000;
    private const uint MEM_FREE_STATE = 0x10000;
    private const uint MEM_PRIVATE = 0x20000;

    private const uint PAGE_NOACCESS = 0x01;
    private const uint PAGE_READONLY = 0x02;
    private const uint PAGE_READWRITE = 0x04;
    private const uint PAGE_EXECUTE = 0x10;
    private const uint PAGE_EXECUTE_READ = 0x20;
    private const uint PAGE_EXECUTE_READWRITE = 0x40;

    private const ulong PageSize = 0x1000;

    public ulong AllocateRaw(ulong desiredAddress, ulong size, uint allocationType, uint rawProtection) =>
        (ulong)Darwin.Alloc((void*)desiredAddress, (nuint)size, allocationType, rawProtection);

    public bool FreeRaw(ulong address, ulong size, uint freeType) =>
        Darwin.Free((void*)address, (nuint)size, freeType);

    public nuint QueryRaw(ulong address, out HostMemory.BasicInfo info)
    {
        lock (HostViewRegions.Gate)
            if (MacMappedCopyState.Ledger?.IsInternalAliasAddress(address) == true)
            { info = default; return 0; }
        if (HostViewRegions.TryQuery(address, out info) || TryQueryTwin(address, out info)) return (nuint)sizeof(HostMemory.BasicInfo);
        return Darwin.Query((void*)address, out info);
    }

    // The view table names memory by the guest's address. Code on a stack in the blocked window runs with RSP at the
    // twin, so whoever asks by an address taken from a register asks by the twin and gets its answer in twins.
    private static bool TryQueryTwin(ulong address, out HostMemory.BasicInfo info)
    {
        var guest = GuestAddressWindow.ToGuest(address);
        if (guest == address || !HostViewRegions.TryQuery(guest, out info))
        {
            info = default;
            return false;
        }

        // What a mapping has beyond the window's edges is not beside the twins.
        var end = Math.Min(info.BaseAddress + info.RegionSize, GuestAddressWindow.End);
        info.RegionSize = end - info.BaseAddress;
        info.BaseAddress += GuestAddressWindow.TwinOffset;
        info.AllocationBase = Math.Max(info.AllocationBase, GuestAddressWindow.Start) + GuestAddressWindow.TwinOffset;
        return true;
    }

    public ulong Allocate(ulong desiredAddress, ulong size, HostPageProtection protection)
    {
        return (ulong)Darwin.Alloc(
            (void*)desiredAddress,
            (nuint)size,
            MEM_COMMIT | MEM_RESERVE,
            ToNativeProtection(protection));
    }

    public ulong Reserve(ulong desiredAddress, ulong size, HostPageProtection protection)
    {
        return (ulong)Darwin.Alloc(
            (void*)desiredAddress,
            (nuint)size,
            MEM_RESERVE,
            ToNativeProtection(protection));
    }

    public bool Commit(ulong address, ulong size, HostPageProtection protection)
    {
        return Darwin.Alloc(
            (void*)address,
            (nuint)size,
            MEM_COMMIT,
            ToNativeProtection(protection)) != null;
    }

    public bool Free(ulong address)
    {
        return Darwin.Free((void*)address, 0, MEM_RELEASE);
    }

    public bool Protect(
        ulong address,
        ulong size,
        HostPageProtection protection,
        out uint rawOldProtection)
    {
        return Darwin.Protect(
            (void*)address,
            (nuint)size,
            ToNativeProtection(protection),
            out rawOldProtection);
    }

    public bool ProtectRaw(
        ulong address,
        ulong size,
        uint rawProtection,
        out uint rawOldProtection)
    {
        return Darwin.Protect(
            (void*)address,
            (nuint)size,
            rawProtection,
            out rawOldProtection);
    }

    public bool WriteCode(ulong address, ReadOnlySpan<byte> code) => Darwin.WriteCode(address, code);

    public string? DescribeNativeRegion(ulong address, ulong size) =>
        MacHostViews.DescribeNativeRegion(address, size);

    public bool Query(ulong address, out HostRegionInfo info)
    {
        if (QueryRaw(address, out var nativeInfo) == 0)
        {
            info = default;
            return false;
        }

        info = new HostRegionInfo(
            nativeInfo.BaseAddress,
            nativeInfo.AllocationBase,
            nativeInfo.RegionSize,
            nativeInfo.State switch
            {
                MEM_COMMIT => HostRegionState.Committed,
                MEM_RESERVE => HostRegionState.Reserved,
                _ => HostRegionState.Free,
            },
            nativeInfo.State,
            ToHostProtection(nativeInfo.Protect),
            nativeInfo.Protect,
            nativeInfo.AllocationProtect);
        return true;
    }

    public void FlushInstructionCache(ulong address, ulong size)
    {
        _ = address;
        _ = size;
        // The supported macOS process is x86-64 (including Rosetta 2), whose
        // instruction cache is coherent. A future arm64 backend must call
        // sys_icache_invalidate here.
    }

    private static uint ToNativeProtection(HostPageProtection protection) => protection switch
    {
        HostPageProtection.NoAccess => PAGE_NOACCESS,
        HostPageProtection.ReadOnly => PAGE_READONLY,
        HostPageProtection.ReadWrite => PAGE_READWRITE,
        HostPageProtection.Execute => PAGE_EXECUTE,
        HostPageProtection.ReadExecute => PAGE_EXECUTE_READ,
        HostPageProtection.ReadWriteExecute => PAGE_EXECUTE_READWRITE,
        HostPageProtection.ExecuteWriteCopy => PAGE_EXECUTE_READWRITE,
        _ => throw new ArgumentOutOfRangeException(nameof(protection), protection, null),
    };

    private static HostPageProtection ToHostProtection(uint protection) => protection switch
    {
        PAGE_READONLY => HostPageProtection.ReadOnly,
        PAGE_READWRITE => HostPageProtection.ReadWrite,
        PAGE_EXECUTE => HostPageProtection.Execute,
        PAGE_EXECUTE_READ => HostPageProtection.ReadExecute,
        PAGE_EXECUTE_READWRITE => HostPageProtection.ReadWriteExecute,
        _ => HostPageProtection.NoAccess,
    };

    private static partial class Darwin
    {
        private const int PROT_NONE = 0x0;
        private const int PROT_READ = 0x1;
        private const int PROT_WRITE = 0x2;
        private const int PROT_EXEC = 0x4;

        private const int MAP_PRIVATE = 0x02;
        private const int MAP_ANON = 0x1000;

        // Darwin has no MAP_NORESERVE: swap accounting is not requestable per
        // mapping, so a reserve-only mapping passes no extra flag.
        private const int MAP_NORESERVE = 0;

        private const int KERN_SUCCESS = 0;

        // Eight threads that do nothing but run the page's code had a write refused 40 times in a row at most.
        private const int MaximumCodeWriteRefusals = 10_000;

        // On Darwin fixed placement is represented by the absence of
        // VM_FLAGS_ANYWHERE. Do not add VM_FLAGS_OVERWRITE: overlap must fail.
        private const int VM_FLAGS_FIXED = 0;

        private static readonly nint MAP_FAILED = -1;

        private static readonly object Gate = new();
        internal static bool IsMappingGateHeld => Monitor.IsEntered(Gate);
        private static readonly SortedList<ulong, Region> Regions = new();

        public sealed class Region
        {
            public ulong Base;
            public ulong Size;
            public uint DefaultProtect;
            public PageProtectionRuns? PageProtects;
            public bool UsesMachAllocation;
            public OwnedAnonymousAllocation? ExclusiveOwner;

            public ulong End => Base + Size;

            public uint ProtectAt(ulong pageAddress)
            {
                return PageProtects is not null && PageProtects.TryFind(pageAddress, out _, out var overriden) ? overriden : DefaultProtect;
            }
        }

        public static void* Alloc(void* address, nuint size, uint allocationType, uint protect)
        {
            if (size == 0)
            {
                return null;
            }

            var alignedSize = AlignUp((ulong)size, PageSize);
            var viewGateEnteredOnce = !Monitor.IsEntered(HostViewRegions.Gate);

            lock (Gate)
            lock (HostViewRegions.Gate)
            {
                var ledger = MacMappedCopyState.Ledger;
                if ((allocationType & MEM_RESERVE) != 0 &&
                    !MacMappedCopyState.WaitForAnonymousPlacementLocked(viewGateEnteredOnce)) return null;
                if (address != null && (allocationType & MEM_RESERVE) != 0 &&
                    ledger is not null && !ledger.BeforeNativeEffect((ulong)address, alignedSize)) return null;
                // The dormant controlled adapter owns full native extents.
                // Legacy desired-address/commit/fixed-fallback routes cannot bypass it.
                if ((allocationType & MEM_RESERVE) != 0 && NewAnonymousPlacementExcludedLocked()) return null;
                if (address != null && OverlapsOwnedEffectLocked((ulong)address, alignedSize)) return null;
                if (allocationType == MEM_COMMIT && address != null &&
                    TryFindRegionLocked((ulong)address, out var existing))
                {
                    // Note: MEM_RESERVE requests that overlap an existing
                    // region must fail like Win32 does; only a pure commit
                    // may target pages inside a tracked mapping.
                    // Commit inside an existing mapping: the pages are already
                    // backed (demand paged), so only apply the protection.
                    var start = AlignDown((ulong)address, PageSize);
                    var end = AlignUp((ulong)address + alignedSize, PageSize);
                    if (end <= start || end > existing.End)
                    {
                        // Win32 fails a commit that runs past its reservation
                        // instead of committing a prefix; committing partially
                        // here would let callers believe the whole range is
                        // usable.
                        return null;
                    }

                    if (ledger is not null && !ledger.BeforeNativeEffect(start, end - start)) return null;
                    if (mprotect((nint)start, (nuint)(end - start), ToPosixProtect(protect)) != 0)
                    {
                        return null;
                    }

                    SetProtectRangeLocked(existing, start, end - start, protect);
                    return address;
                }

                if ((allocationType & MEM_RESERVE) == 0)
                {
                    // MEM_COMMIT alone outside any known region is invalid here.
                    return null;
                }

                var posixProtect = ToPosixProtect(protect);
                var flags = MAP_PRIVATE | MAP_ANON;
                if ((allocationType & MEM_COMMIT) == 0)
                {
                    // Reserve-only: keep the requested protection so the region
                    // is usable without a separate commit step. MAP_NORESERVE
                    // is zero here (see above), so this is a no-op on Darwin
                    // and kept only to mirror the Linux backend's shape.
                    flags |= MAP_NORESERVE;
                }

                nint result;
                var usesMachAllocation = false;
                if (address != null)
                {
                    // Win32 maps at exactly the requested address or fails
                    // without touching existing mappings. Fail up front on
                    // any overlap we track, then place the mapping. Darwin
                    // lacks MAP_FIXED_NOREPLACE and plain MAP_FIXED would
                    // silently clobber untracked host memory (dyld, the
                    // runtime's JIT heap, Rosetta), so pass the address as a
                    // hint instead -- the kernel honors it when the range is
                    // free and relocates the mapping otherwise, which we
                    // treat as failure.
                    if (OverlapsTrackedRegionLocked((ulong)address, alignedSize))
                    {
                        Trace($"exact overlap: addr=0x{(ulong)address:X16} size=0x{alignedSize:X}");
                        return null;
                    }

                    result = mmap((nint)address, (nuint)alignedSize, posixProtect, flags, -1, 0);
                    if (result != MAP_FAILED && (ulong)result != (ulong)address)
                    {
                        munmap(result, (nuint)alignedSize);
                        result = MAP_FAILED;
                    }

                    if (result == MAP_FAILED)
                    {
                        // The hint-only attempt above didn't land at the requested
                        // address. mach_vm_allocate with fixed placement and no
                        // overwrite flag atomically maps the requested range or
                        // fails if any host mapping already owns it. Unlike
                        // MAP_FIXED, it cannot clobber CLR, dyld, JIT, or Rosetta
                        // memory that is absent from our shadow table.
                        Trace($"exact mmap hint failed, retrying with fixed Mach allocation: addr=0x{(ulong)address:X16}");
                        result = AllocateDarwinFixed(
                            (nint)address,
                            alignedSize,
                            posixProtect);
                        usesMachAllocation = result != MAP_FAILED;
                    }

                    if (result == MAP_FAILED || (ulong)result != (ulong)address)
                    {
                        Trace($"exact mmap failed: addr=0x{(ulong)address:X16} got=0x{(ulong)result:X16} size=0x{alignedSize:X} errno={Marshal.GetLastPInvokeError()}");
                        if (result != MAP_FAILED)
                        {
                            munmap(result, (nuint)alignedSize);
                        }

                        return null;
                    }
                }
                else
                {
                    result = mmap(0, (nuint)alignedSize, posixProtect, flags, -1, 0);
                    if (result == MAP_FAILED)
                    {
                        Trace($"mmap failed: size=0x{alignedSize:X} errno={Marshal.GetLastPInvokeError()}");
                        return null;
                    }
                }

                HostMemory.OnMappingChanged();
                Regions[(ulong)result] = new Region
                {
                    Base = (ulong)result,
                    Size = alignedSize,
                    DefaultProtect = protect,
                    UsesMachAllocation = usesMachAllocation,
                };

                return (void*)result;
            }
        }

        public static bool Free(void* address, nuint size, uint freeType)
        {
            _ = size;
            _ = freeType;

            lock (Gate)
            lock (HostViewRegions.Gate)
            {
                if (!Regions.TryGetValue((ulong)address, out var region))
                {
                    return false;
                }

                if (OverlapsOwnedEffectLocked(region.Base, region.Size)) return false;
                if (MacMappedCopyState.Ledger is { } ledger && !ledger.BeforeNativeEffect(region.Base, region.Size)) return false;
                var released = region.UsesMachAllocation
                    ? mach_vm_deallocate(mach_task_self(), (ulong)address, region.Size) == KERN_SUCCESS
                    : munmap((nint)address, (nuint)region.Size) == 0;
                if (released)
                {
                    HostMemory.OnMappingChanged();
                    Regions.Remove((ulong)address);
                }

                return released;
            }
        }

        public static bool Protect(void* address, nuint size, uint newProtect, out uint oldProtect)
        {
            oldProtect = PAGE_NOACCESS;
            if (size == 0)
            {
                return false;
            }

            var start = AlignDown((ulong)address, PageSize);
            var end = AlignUp((ulong)address + size, PageSize);

            lock (Gate)
            lock (HostViewRegions.Gate)
            {
                if (end <= start || OverlapsOwnedEffectLocked(start, end - start)) return false;
                if (!TryFindRegionLocked(start, out var region) || end > region.End)
                {
                    return false;
                }

                var ledger = MacMappedCopyState.Ledger;
                var prepared = newProtect is PAGE_NOACCESS or PAGE_READONLY or PAGE_READWRITE or
                    PAGE_EXECUTE or PAGE_EXECUTE_READ or PAGE_EXECUTE_READWRITE
                    ? ledger?.PrepareProtectionChange(start, end - start, ToHostProtection(newProtect)) : null;
                if (ledger is not null && !ledger.BeginProtectionChange(prepared, start, end - start)) return false;
                var complete = false;
                try
                {
                    oldProtect = region.ProtectAt(start);
                    if (mprotect((nint)start, (nuint)(end - start), ToPosixProtect(newProtect)) != 0) return false;
                    SetProtectRangeLocked(region, start, end - start, newProtect);
                    complete = true;
                    return true;
                }
                finally { ledger?.CompleteProtectionChange(prepared, complete); }
            }
        }

        /// <summary>
        /// Every protection change this process asks for takes the gates held here. Rosetta makes its own: it closes a page
        /// to writes when a thread runs code of it that is not translated yet, between the opening of the page and the
        /// write as well. It opens the page again when a store faults, but passes some of those faults on, and one in
        /// managed code on a guest thread ends the process. So the kernel does the write: it refuses a closed page
        /// instead of faulting, and the page is opened again. What is written to an open page is seen by every thread
        /// that runs it afterwards, since no page is open while a translation of it is in use.
        /// </summary>
        public static bool WriteCode(ulong address, ReadOnlySpan<byte> code)
        {
            if (code.IsEmpty || (ulong)code.Length > PageSize || address > ulong.MaxValue - 2 * PageSize)
            {
                return false;
            }

            var start = AlignDown(address, PageSize);
            var pages = (int)((AlignUp(address + (ulong)code.Length, PageSize) - start) / PageSize);
            Span<uint> before = stackalloc uint[pages];
            lock (Gate)
            lock (HostViewRegions.Gate)
            {
                if (OverlapsOwnedEffectLocked(start, (ulong)pages * PageSize))
                {
                    return false;
                }

                var open = 0;
                try
                {
                    for (; open < pages; open++)
                    {
                        var page = start + (ulong)open * PageSize;
                        if (!TryFindRegionLocked(page, out var region))
                        {
                            return false;
                        }

                        before[open] = region.ProtectAt(page);
                        if (before[open] is not (PAGE_READWRITE or PAGE_EXECUTE_READWRITE) &&
                            !Protect((void*)page, (nuint)PageSize, PAGE_EXECUTE_READWRITE, out _))
                        {
                            return false;
                        }
                    }

                    fixed (byte* source = code)
                    {
                        for (var refusals = 0; mach_vm_write(mach_task_self(), address, (nuint)source, (uint)code.Length) != KERN_SUCCESS; refusals++)
                        {
                            if (refusals == MaximumCodeWriteRefusals)
                            {
                                return false;
                            }

                            for (var index = 0; index < pages; index++)
                            {
                                var protection = before[index] == PAGE_READWRITE ? PAGE_READWRITE : PAGE_EXECUTE_READWRITE;
                                if (!Protect((void*)(start + (ulong)index * PageSize), (nuint)PageSize, protection, out _))
                                {
                                    return false;
                                }
                            }
                        }
                    }

                    return true;
                }
                finally
                {
                    while (--open >= 0)
                    {
                        if (before[open] is not (PAGE_READWRITE or PAGE_EXECUTE_READWRITE))
                        {
                            Protect((void*)(start + (ulong)open * PageSize), (nuint)PageSize, before[open], out _);
                        }
                    }
                }
            }
        }

        public static nuint Query(void* address, out HostMemory.BasicInfo info)
        {
            info = default;
            var pageAddress = AlignDown((ulong)address, PageSize);

            lock (Gate)
            {
                // Cookie survives a failed setup even without a logical Region.
                if (ContainsUnknownOwnedPageLocked(pageAddress)) return 0;
                if (TryFindRegionLocked(pageAddress, out var region))
                {
                    // Win32 VirtualQuery reports a run of pages sharing the
                    // same protection, so stop the run where it changes.
                    if (region.ExclusiveOwner is { } uncertain && uncertain.IsUnknownAt(pageAddress)) return 0;
                    if (region.ExclusiveOwner is { } owner && !owner.IsMappedAt(pageAddress))
                    {
                        info.BaseAddress = pageAddress;
                        info.RegionSize = owner.UnmappedRunEnd(pageAddress) - pageAddress;
                        info.State = MEM_FREE_STATE;
                        info.AllocationProtect = PAGE_NOACCESS;
                        info.Protect = PAGE_NOACCESS;
                        return (nuint)sizeof(HostMemory.BasicInfo);
                    }
                    uint protect;
                    ulong runEnd;
                    if (region.PageProtects is not { } pageProtects)
                    {
                        protect = region.DefaultProtect;
                        runEnd = region.End;
                    }
                    else if (pageProtects.TryFind(pageAddress, out runEnd, out protect))
                    {
                        // The few pages of an owned allocation can go away one by one.
                        if (region.ExclusiveOwner is { } holder)
                        {
                            var next = pageAddress + PageSize;
                            while (next < runEnd && holder.IsMappedAt(next) && !holder.IsUnknownAt(next))
                            {
                                next += PageSize;
                            }

                            runEnd = next;
                        }
                    }
                    else
                    {
                        protect = region.DefaultProtect;
                        runEnd = Math.Min(pageProtects.NextStart(pageAddress), region.End);
                    }

                    info.BaseAddress = pageAddress;
                    info.AllocationBase = region.Base;
                    info.AllocationProtect = region.DefaultProtect;
                    info.RegionSize = runEnd - pageAddress;
                    info.State = MEM_COMMIT;
                    info.Protect = protect;
                    info.Type = MEM_PRIVATE;
                    return (nuint)sizeof(HostMemory.BasicInfo);
                }

                // Untracked host memory (runtime heaps, stacks, libraries) is
                // reported as a free block reaching to the next tracked region
                // so scanning callers keep advancing.
                var above = FirstRegionAboveLocked(pageAddress);
                var nextBase = above < Regions.Count ? Regions.Keys[above] : ulong.MaxValue;

                info.BaseAddress = pageAddress;
                info.AllocationBase = 0;
                info.AllocationProtect = PAGE_NOACCESS;
                info.RegionSize = (nextBase == ulong.MaxValue ? pageAddress + PageSize : nextBase) - pageAddress;
                info.State = MEM_FREE_STATE;
                info.Protect = PAGE_NOACCESS;
                info.Type = 0;
                return (nuint)sizeof(HostMemory.BasicInfo);
            }
        }

        private static bool OverlapsTrackedRegionLocked(ulong start, ulong size)
        {
            var next = FirstRegionAboveLocked(start);
            return (next > 0 && start < Regions.Values[next - 1].End) || (next < Regions.Count && Regions.Keys[next] < start + size);
        }

        private static bool TryFindRegionLocked(ulong address, out Region region)
        {
            var next = FirstRegionAboveLocked(address);
            region = next > 0 ? Regions.Values[next - 1] : null!;
            return next > 0 && address < region.End;
        }

        // Regions do not overlap, so an address is in the one before this index or in none. There can be tens of
        // thousands: the code of a title that uses the blocked window has that many small blocks beside it.
        private static int FirstRegionAboveLocked(ulong address)
        {
            var bases = Regions.Keys;
            var (low, high) = (0, bases.Count);
            while (low < high)
            {
                var middle = low + ((high - low) >> 1);
                (low, high) = bases[middle] > address ? (low, middle) : (middle + 1, high);
            }

            return low;
        }

        private static void SetProtectRangeLocked(Region region, ulong start, ulong size, uint protect)
        {
            HostMemory.OnMappingChanged();
            if (start == region.Base && size >= region.Size)
            {
                region.DefaultProtect = protect;
                region.PageProtects = null;
                return;
            }

            region.PageProtects ??= new PageProtectionRuns();
            region.PageProtects.Set(start, start + size, protect == region.DefaultProtect ? null : protect);
        }

        private static int ToPosixProtect(uint win32Protect)
        {
            return win32Protect switch
            {
                PAGE_NOACCESS => PROT_NONE,
                PAGE_READONLY => PROT_READ,
                PAGE_READWRITE => PROT_READ | PROT_WRITE,
                PAGE_EXECUTE => PROT_READ | PROT_EXEC,
                PAGE_EXECUTE_READ => PROT_READ | PROT_EXEC,
                PAGE_EXECUTE_READWRITE => PROT_READ | PROT_WRITE | PROT_EXEC,
                _ => PROT_READ | PROT_WRITE
            };
        }

        private static nint AllocateDarwinFixed(nint requestedAddress, ulong size, int posixProtect)
        {
            var address = (ulong)requestedAddress;
            var result = mach_vm_allocate(
                mach_task_self(),
                ref address,
                size,
                VM_FLAGS_FIXED);
            if (result != KERN_SUCCESS || address != (ulong)requestedAddress)
            {
                if (result == KERN_SUCCESS)
                {
                    _ = mach_vm_deallocate(mach_task_self(), address, size);
                }

                Trace(
                    $"fixed Mach allocation failed: addr=0x{(ulong)requestedAddress:X16} " +
                    $"size=0x{size:X} kern_return={result}");
                return MAP_FAILED;
            }

            if (mprotect((nint)address, (nuint)size, posixProtect) == 0)
            {
                return (nint)address;
            }

            var error = Marshal.GetLastPInvokeError();
            _ = mach_vm_deallocate(mach_task_self(), address, size);
            Trace(
                $"fixed Mach allocation protection failed: addr=0x{address:X16} " +
                $"size=0x{size:X} errno={error}");
            return MAP_FAILED;
        }

        private static void Trace(string message)
        {
            if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_VMEM"), "1", StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"[HOSTMEM] {message}");
            }
        }

        private static ulong AlignDown(ulong value, ulong alignment) => value & ~(alignment - 1);

        private static ulong AlignUp(ulong value, ulong alignment) => checked((value + alignment - 1) & ~(alignment - 1));

        [DllImport("libc", SetLastError = true)]
        private static extern nint mmap(nint addr, nuint length, int prot, int flags, int fd, long offset);

        [DllImport("libc", SetLastError = true)]
        private static extern int munmap(nint addr, nuint length);

        [DllImport("libc", SetLastError = true)]
        private static extern int mprotect(nint addr, nuint length, int prot);

        [DllImport("libSystem.B.dylib")]
        private static extern uint mach_task_self();

        [DllImport("libSystem.B.dylib")]
        private static extern int mach_vm_allocate(uint target, ref ulong address, ulong size, int flags);

        [DllImport("libSystem.B.dylib")]
        private static extern int mach_vm_deallocate(uint target, ulong address, ulong size);

        [DllImport("libSystem.B.dylib")]
        private static extern int mach_vm_write(uint target, ulong address, nuint data, uint dataCount);
    }
}
