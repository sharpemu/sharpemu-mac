// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Diagnostics;
using SharpEmu.Libs.Media;
using SharpEmu.Logging;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Text;
using System.Threading;
using System.Runtime.InteropServices;
using System.Linq;
using System.Globalization;
using System.Security.Cryptography;
using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    private const int MaxGuestStringLength = 4096;
    internal const FileShare GuestFileShare = FileShare.ReadWrite | FileShare.Delete;
    private const int WideCharSize = sizeof(ushort);
    private const int MemsetChunkSize = 16 * 1024;
    // An in-place clear is handed to the memory in pieces of at most this size.
    private const int MemsetInPlaceChunkSize = 256 * 1024 * 1024;
    private static readonly byte[] _zeroChunk = new byte[MemsetChunkSize];
    // Clears at least this large fill the guest mapping in place; smaller ones stay on the staged path.
    private const ulong InPlaceMemsetThreshold = 64 * 1024;
    // SHARPEMU_MEMSET_INPLACE=0 sends every memset through the staged chunk loop again.
    private static readonly bool InPlaceMemsetEnabled =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_MEMSET_INPLACE"), "0", StringComparison.Ordinal);
    // SHARPEMU_LOG_LIBC_ALLOC=1 traces every malloc/calloc/realloc/free; read once, not per call.
    private static readonly bool LogLibcAllocations =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_LIBC_ALLOC"), "1", StringComparison.Ordinal);
    private static readonly GuestSpanFill<byte> FillWithByte = static (value, destination) =>
    {
        destination.Fill(value);
        return destination.Length;
    };
    private const int O_WRONLY = 0x1;
    private const int O_RDWR = 0x2;
    private const int O_APPEND = 0x8;
    private const int O_CREAT = 0x0200;
    private const int O_EXCL = 0x0800;
    private const int KernelReadOnlyFileSystem = unchecked((int)0x8002001E);
    private const int KernelFileAlreadyExists = unchecked((int)0x80020011);
    private const int KernelIsDirectory = unchecked((int)0x80020015);
    private const int KernelBrokenPipe = unchecked((int)0x80020020);
    private const int KernelDirectoryNotEmpty = unchecked((int)0x80020042);
    private const int O_TRUNC = 0x0400;
    private const int O_DIRECTORY = 0x00020000;
    private const int OrbisKernelMapFixed = 0x0010;
    private const int OrbisKernelMapOpMapDirect = 0;
    private const int OrbisKernelMapOpUnmap = 1;
    private const int OrbisKernelMapOpProtect = 2;
    private const int OrbisKernelMapOpMapFlexible = 3;
    private const int OrbisKernelMapOpTypeProtect = 4;
    private const int OrbisKernelBatchMapEntrySize = 32;
    private const int OrbisKernelBatchMapEntryStartOffset = 0;
    private const int OrbisKernelBatchMapEntryOffsetOffset = 8;
    private const int OrbisKernelBatchMapEntryLengthOffset = 16;
    private const int OrbisKernelBatchMapEntryProtectionOffset = 24;
    private const int OrbisKernelBatchMapEntryTypeOffset = 25;
    private const int OrbisKernelBatchMapEntryOperationOffset = 28;
    private const ulong OrbisPageSize = 0x4000;
    private const int OrbisProtCpuRead = 0x01;
    private const int OrbisProtCpuWrite = 0x02;
    private const int OrbisProtCpuExec = 0x04;
    private const int OrbisProtGpuRead = 0x10;
    private const int OrbisProtGpuWrite = 0x20;
    private const int OrbisProtCpuReadWrite = OrbisProtCpuRead | OrbisProtCpuWrite;
    private const int SeekSet = 0;
    private const int SeekCur = 1;
    private const int SeekEnd = 2;
    private const int OrbisVirtualQueryInfoSize = 72;
    private const int OrbisKernelMaximumNameLength = 32;
    private const uint MemCommit = 0x1000;
    private const uint HostPageNoAccess = 0x01;
    private const uint HostPageReadOnly = 0x02;
    private const uint HostPageReadWrite = 0x04;
    private const uint HostPageWriteCopy = 0x08;
    private const uint HostPageExecute = 0x10;
    private const uint HostPageExecuteRead = 0x20;
    private const uint HostPageExecuteReadWrite = 0x40;
    private const uint HostPageExecuteWriteCopy = 0x80;
    private const uint HostPageGuard = 0x100;
    private const int Enoent = 2;
    private const int Ebadf = 9;
    private const int Enomem = 12;
    private const int Eacces = 13;
    private const int Efault = 14;
    private const int Einval = 22;
    private const int Erange = 34;
    private const int Struncate = 80;
    private const nuint DefaultLibcHeapAlignment = 16;
    // S_IFDIR | 0755 and S_IFREG | 0644: the host's permission bits are not the
    // console's, so report the FreeBSD defaults rather than blanket 0777
    // (an intentional deviation).
    private const ushort KernelStatModeDirectory = 0x41ED;
    private const ushort KernelStatModeRegular = 0x81A4;
    // S_IFCHR | 0666 for device nodes (/dev/random, /dev/urandom).
    private const ushort KernelStatModeCharacterDevice = 0x21B6;
    // FreeBSD sys/syslimits.h: PATH_MAX 1024, NAME_MAX 255.
    private const int GuestPathMax = 1024;
    private const int GuestNameMax = 255;
    private const int KernelStatSize = 120;
    private const int KernelStatStDevOffset = 0;
    private const int KernelStatStInoOffset = 4;
    private const int KernelStatStModeOffset = 8;
    private const int KernelStatStNlinkOffset = 10;
    private const int KernelStatStUidOffset = 12;
    private const int KernelStatStGidOffset = 16;
    private const int KernelStatStRdevOffset = 20;
    private const int KernelStatStAtimOffset = 24;
    private const int KernelStatStMtimOffset = 40;
    private const int KernelStatStCtimOffset = 56;
    private const int KernelStatStSizeOffset = 72;
    private const int KernelStatStBlocksOffset = 80;
    private const int KernelStatStBlksizeOffset = 88;
    private const int KernelStatStFlagsOffset = 92;
    private const int KernelStatStGenOffset = 96;
    private const int KernelStatStLspareOffset = 100;
    private const int KernelStatStBirthtimOffset = 104;

    private static readonly object _fdGate = new();
    private static readonly Dictionary<int, Stream> _openFiles = new();
    private static readonly HashSet<int> _randomDeviceDescriptors = new();
    private static readonly Dictionary<int, HostMovieBridge.BinkGuestCompletionShim>
        _binkGuestCompletionShims = new();
    private static readonly Dictionary<int, string> _observedBinkGuestFiles = new();
    private static readonly Dictionary<int, OpenDirectory> _openDirectories = new();
    private static readonly object _libcAllocGate = new();
    private static readonly object _memoryGate = new();
    private static readonly object _ioTraceGate = new();
    private static readonly object _statCacheGate = new();
    private static readonly object _guestMountGate = new();
    private static DirectMemoryAllocationMap _directAllocations = new(DefaultDirectMemoryBytes);
    private static readonly Dictionary<ulong, LibcHeapAllocation> _libcAllocations = new();
    // Keep mappings in address order for range and virtual-memory queries.
    private static readonly MappedRegionTable _mappedRegions = new();
    private static readonly Dictionary<string, string> _guestMounts = new(StringComparer.Ordinal);
    // Registered mounts that reject mutation (e.g. a save data mount opened with
    // SCE_SAVE_DATA_MOUNT_MODE_RDONLY). Guarded by _guestMountGate.
    private static readonly HashSet<string> _readOnlyGuestMounts = new(StringComparer.Ordinal);
    private static readonly HashSet<string> _tracedStatResults = new(StringComparer.Ordinal);
    // Both caches memoize host filesystem probe outcomes, so their key
    // equivalence must match the host filesystem's — see HostFsPath. On a
    // case-sensitive host an ignore-case cache aliases distinct paths: a
    // cached miss for "/app0/DATA.BIN" keeps answering NOT_FOUND for
    // "/app0/Data.bin" even though that file exists.
    private static readonly HashSet<string> _negativeStatCache = new(HostFsPath.Comparer);
    private static readonly ConcurrentDictionary<string, ulong> _aprFileSizeCache = new(HostFsPath.Comparer);
    // Mount components already found to exist without being reparse points. Titles resolve
    // every asset path at startup; re-reading each directory's attributes costs seconds.
    private static readonly ConcurrentDictionary<string, byte> _verifiedMountComponents = new(HostFsPath.Comparer);
    private static readonly ConcurrentDictionary<string, string> _fullMountRoots = new(StringComparer.Ordinal);
    // One lowest-free descriptor table for files, directories, devices and sockets.
    internal static readonly GuestFileDescriptorTable GuestDescriptors = new();
    private static string _applicationTitleId = "UNKNOWN";

    internal static string ApplicationTitleId => Volatile.Read(ref _applicationTitleId);

    public static void ConfigureApplicationInfo(string? titleId)
    {
        var value = string.IsNullOrWhiteSpace(titleId) ? "UNKNOWN" : titleId.Trim();
        Span<char> sanitized = value.Length <= 128
            ? stackalloc char[value.Length]
            : new char[value.Length];
        for (var index = 0; index < value.Length; index++)
        {
            var character = value[index];
            sanitized[index] = char.IsAsciiLetterOrDigit(character) || character is '-' or '_'
                ? char.ToUpperInvariant(character)
                : '_';
        }

        Volatile.Write(ref _applicationTitleId, new string(sanitized));
    }

    /// <summary>
    /// The lowest free guest descriptor, or -1 when the table is full (EMFILE).
    /// </summary>
    internal static int AllocateGuestFileDescriptor(int minimum = GuestFileDescriptorTable.FirstAllocatable) =>
        GuestDescriptors.TryAllocate(out var fd, minimum) ? fd : -1;

    internal static void ReleaseGuestFileDescriptor(int fd) => GuestDescriptors.Release(fd);

    // True while another descriptor still shares this open file description
    // (dup/dup2/F_DUPFD). Caller holds _fdGate.
    private static bool IsStreamSharedLocked(Stream stream, int exceptFd)
    {
        foreach (var (otherFd, other) in _openFiles)
        {
            if (otherFd != exceptFd && ReferenceEquals(other, stream))
            {
                return true;
            }
        }

        return false;
    }

    private static ulong _nextVirtualAddress;
    // Start the address search outside the host memory regions.
    // On macOS, also exclude the range the host keeps to itself.
    private static readonly ulong DefaultMapSearchBase =
        OperatingSystem.IsWindows() ? 0x1_0000_0000UL :
        OperatingSystem.IsMacOS() ? GuestMemoryLayout.HostPlacementStart : 0x20_0000_0000UL;
    private const ulong Gen5KernelPlacementBase = 0x2_0000_0000UL;

    // The PS5 kernel places Gen5 mappings from 0x2_0000_0000 (upstream #1242), and a guest sees the
    // addresses it is given. macOS's guard region is [0xF_C000_0000, 0x70_0000_0000), above that base:
    // in the x64 process [0x2_0000_0000, 0xF_C000_0000) is free and mappable (probe on macOS 27.2.1
    // under Rosetta 2, 2026-12-16: fixed mach_vm_allocate succeeds up to 0xF_BFFF_0000 and fails with
    // KERN_NO_SPACE from 0xF_C000_0000 to 0x70_0000_0000), so the Gen5 base applies there too. A search
    // that runs into the guard moves past it: the host refuses the reservation and the backing search
    // jumps to the next unmapped host range. SHARPEMU_GEN5_LOW_PLACEMENT=0 keeps the old macOS base
    // (DefaultMapSearchBase) for Gen5 titles. So does a host that has its own memory in the low range
    // (GuestMemoryLayout.LowAddressesAreGuests), where a title's mappings would end up between the host's.
    private static readonly bool Gen5LowPlacementOnMacOS =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_GEN5_LOW_PLACEMENT"), "0", StringComparison.Ordinal);

    internal static bool? Gen5LowPlacementOverride { get; set; }

    private static ulong GuestPlacementBase(CpuContext ctx) =>
        ctx.TargetGeneration == Generation.Gen5 &&
        (!OperatingSystem.IsMacOS() ||
         (Gen5LowPlacementOverride ?? (Gen5LowPlacementOnMacOS && GuestMemoryLayout.LowAddressesAreGuests)))
            ? Gen5KernelPlacementBase
            : DefaultMapSearchBase;
    private static ulong _threadAtexitCountCallback;
    private static ulong _threadAtexitReportCallback;
    private static ulong _threadDtorsCallback;
    private static int _nullMemsetRecoveryCount;
    private static int _nonCanonicalMemsetRecoveryCount;
    private static int _inaccessibleMemsetRecoveryCount;
    private static int _hostMemoryWriteFallbackCount;
    private static int _hostMemoryReadFallbackCount;
    private static int _nullWcscpyRecoveryCount;
    private static int _nullStrcasecmpRecoveryCount;
    private static string? _cachedApp0Root;
    private static string? _cachedDownload0Root;

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryBasicInformation
    {
        public nint BaseAddress;
        public nint AllocationBase;
        public uint AllocationProtect;
        public nuint RegionSize;
        public uint State;
        public uint Protect;
        public uint Type;
    }

    private static int _mapFailureReports;

    private static void ReportMapFailure(string reason, ulong address, ulong length, ulong directMemoryStart, ulong flags)
    {
        if (Interlocked.Increment(ref _mapFailureReports) > 16 && !ShouldTraceDirectMemory())
        {
            return;
        }

        var region = VirtualQuery((nint)address, out var info, 0) == 0
            ? "unknown"
            : $"base=0x{info.BaseAddress:X} allocation_base=0x{info.AllocationBase:X} size=0x{info.RegionSize:X} state=0x{info.State:X} type=0x{info.Type:X} protect=0x{info.Protect:X}";
        // The provider tables above know only what this process mapped through them; the OS's own map names what
        // else blocks the range (on macOS: the runtime, Rosetta, or the macOS 27 GPU carveout).
        string? native;
        try
        {
            native = SharpEmu.HLE.Host.HostMemoryAuthority.Current.DescribeNativeRegion(address, length);
        }
        catch (Exception exception) when (exception is InvalidOperationException or NotSupportedException)
        {
            native = null;
        }

        Console.Error.WriteLine($"[LOADER][WARN] map_direct failed={reason} address=0x{address:X} size=0x{length:X} offset=0x{directMemoryStart:X} " +
            $"flags=0x{flags:X} host_region: {region}{(native is null ? string.Empty : $" host_map: {native}")}");
    }

    private static unsafe nuint VirtualQuery(nint lpAddress, out MemoryBasicInformation lpBuffer, nuint dwLength)
    {
        _ = dwLength;
        var result = HostMemory.Query((void*)lpAddress, out var info);
        lpBuffer = default;
        lpBuffer.BaseAddress = (nint)info.BaseAddress;
        lpBuffer.AllocationBase = (nint)info.AllocationBase;
        lpBuffer.AllocationProtect = info.AllocationProtect;
        lpBuffer.RegionSize = (nuint)info.RegionSize;
        lpBuffer.State = info.State;
        lpBuffer.Protect = info.Protect;
        lpBuffer.Type = info.Type;
        return result;
    }

    private static unsafe bool VirtualProtect(nint lpAddress, nuint dwSize, uint flNewProtect, out uint lpflOldProtect) =>
        HostMemory.Protect((void*)lpAddress, dwSize, flNewProtect, out lpflOldProtect);

    private sealed class OpenDirectory
    {
        public required string Path { get; init; }
        public string? GuestPath { get; init; }
        public required string[] Entries { get; init; }
        public int NextIndex { get; set; }
    }

    private enum LibcHeapKind : byte { HostHGlobal, GuestSmall, GuestLarge }

    private readonly record struct LibcHeapAllocation(
        nint BaseAddress,
        nuint Size,
        nuint Alignment,
        nuint Capacity = 0,
        LibcHeapKind Kind = LibcHeapKind.HostHGlobal,
        LibcGuestHeap? Heap = null);
    private readonly record struct BatchMapEntry(ulong Start, ulong Offset, ulong Length, byte Protection, byte Type, int Operation);

    public static void RegisterGuestPathMount(string guestMountPoint, string hostRoot) =>
        RegisterGuestPathMount(guestMountPoint, hostRoot, readOnly: false);

    /// <summary>
    /// Registers a guest mount; a <paramref name="readOnly"/> mount makes every path under it
    /// fail <see cref="IsReadOnlyGuestMutationPath"/> so writes and creation are refused.
    /// </summary>
    public static void RegisterGuestPathMount(string guestMountPoint, string hostRoot, bool readOnly)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(guestMountPoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(hostRoot);

        var normalizedMountPoint = NormalizeGuestStatCachePath(guestMountPoint);
        if (normalizedMountPoint is null || normalizedMountPoint == "/")
        {
            throw new ArgumentException("Guest mount point must name a directory.", nameof(guestMountPoint));
        }

        var normalizedHostRoot = Path.GetFullPath(hostRoot);
        Directory.CreateDirectory(normalizedHostRoot);
        lock (_guestMountGate)
        {
            _guestMounts[normalizedMountPoint] = normalizedHostRoot;
            // Retail /app0 is a read-only mount unless SHARPEMU_WRITABLE_APP0=1.
            if (readOnly || (!_writableApp0 && normalizedMountPoint.Equals("/app0", StringComparison.Ordinal)))
            {
                _readOnlyGuestMounts.Add(normalizedMountPoint);
            }
            else
            {
                _readOnlyGuestMounts.Remove(normalizedMountPoint);
            }
        }

        InvalidateResolvedGuestPaths();

        lock (_statCacheGate)
        {
            _negativeStatCache.RemoveWhere(path =>
                string.Equals(path, normalizedMountPoint, StringComparison.Ordinal) ||
                path.StartsWith(normalizedMountPoint + "/", StringComparison.Ordinal));
        }
    }

    /// <summary>Removes a guest mount registered by <see cref="RegisterGuestPathMount"/>.</summary>
    public static bool UnregisterGuestPathMount(string guestMountPoint)
    {
        var normalizedMountPoint = NormalizeGuestStatCachePath(guestMountPoint);
        if (normalizedMountPoint is null)
        {
            return false;
        }

        bool removed;
        lock (_guestMountGate)
        {
            removed = _guestMounts.Remove(normalizedMountPoint);
            _readOnlyGuestMounts.Remove(normalizedMountPoint);
        }

        if (removed)
        {
            InvalidateResolvedGuestPaths();
        }

        return removed;
    }

    internal static bool TryAllocateHleData(
        CpuContext ctx,
        ulong length,
        ulong alignment,
        out ulong address)
    {
        address = 0;
        if (length == 0 || length > int.MaxValue)
        {
            return false;
        }

        var mappedLength = AlignUp(length, 0x1000UL);
        var effectiveAlignment = Math.Max(alignment, 0x1000UL);
        if (TryAllocateHleDataFromBacking(ctx, mappedLength, effectiveAlignment, out address))
        {
            return ZeroHleData(ctx, address, mappedLength);
        }

        lock (_memoryGate)
        {
            var desiredAddress = AlignUp(
                _nextVirtualAddress == 0 ? DefaultMapSearchBase : _nextVirtualAddress,
                effectiveAlignment);
            if (!TryReserveGuestVirtualRange(ctx, desiredAddress, mappedLength, OrbisProtCpuReadWrite, effectiveAlignment, out address) ||
                address == 0)
            {
                return false;
            }

            _nextVirtualAddress = Math.Max(_nextVirtualAddress, address + mappedLength);
            ReplaceMappedRegionRangeLocked(new MappedRegion(
                address,
                mappedLength,
                OrbisProtCpuReadWrite,
                IsFlexible: false,
                IsDirect: false,
                DirectStart: 0,
                Traits: MappingTraits.Host));
        }

        return ZeroHleData(ctx, address, mappedLength);
    }

    // The two-process split's layout: HLE data the GPU may read (AGC register-default blobs,
    // AvPlayer frames, the VideoOut label fallback) comes from the guest allocator arena, one view
    // of the shared backing the GPU process sees, instead of a private mapping of its own. Arena
    // memory is not part of the guest's VA map, as for every other arena allocation.
    private static bool TryAllocateHleDataFromBacking(CpuContext ctx, ulong length, ulong alignment, out ulong address)
    {
        address = 0;
        var allocator = ctx.Memory as IGuestMemoryAllocator;
        if (allocator is null && ctx.Memory is ICpuMemoryWrapper { Inner: IGuestMemoryAllocator inner })
        {
            allocator = inner;
        }

        return allocator is { AllocatesFromBacking: true } &&
            allocator.TryAllocateGuestMemory(length, alignment, out address) &&
            address != 0;
    }

    // HLE data starts zeroed, as a fresh mapping is; arena memory may have been used and freed before.
    private static bool ZeroHleData(CpuContext ctx, ulong address, ulong length)
    {
        for (ulong offset = 0; offset < length;)
        {
            var chunkLength = (int)Math.Min((ulong)_zeroChunk.Length, length - offset);
            if (!ctx.Memory.TryWrite(address + offset, _zeroChunk.AsSpan(0, chunkLength)))
            {
                return false;
            }

            offset += (ulong)chunkLength;
        }

        return true;
    }

    [SysAbiExport(
        Nid = "8zTFvBIAIN8",
        ExportName = "memset",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Memset(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var value = (byte)(ctx[CpuRegister.Rsi] & 0xFF);
        var length = ctx[CpuRegister.Rdx];
        if (length == 0)
        {
            ctx[CpuRegister.Rax] = destination;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (destination == 0)
        {
            if (length <= 0x20)
            {
                var recoveryIndex = Interlocked.Increment(ref _nullMemsetRecoveryCount);
                if (recoveryIndex <= 8)
                {
                    Console.Error.WriteLine(
                        $"[LOADER][WARNING] memset null-dst recovery#{recoveryIndex}: rip=0x{ctx.Rip:X16} len=0x{length:X} val=0x{value:X2}");
                }

                ctx[CpuRegister.Rax] = 0;
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }

            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        const ulong CanonicalUserUpper = 0x0000800000000000UL;
        if (destination >= CanonicalUserUpper && length <= 0x40)
        {
            var recoveryIndex = Interlocked.Increment(ref _nonCanonicalMemsetRecoveryCount);
            if (recoveryIndex <= 8)
            {
                Console.Error.WriteLine(
                    $"[LOADER][WARNING] memset non-canonical-dst recovery#{recoveryIndex}: rip=0x{ctx.Rip:X16} dst=0x{destination:X16} len=0x{length:X} val=0x{value:X2}");
            }

            ctx[CpuRegister.Rax] = destination;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        // Only obviously-bogus destinations or absurd sizes are rejected. Large
        // but plausible clears (engines zero multi-hundred-MB resource pools in
        // one call) are allowed; the write loop below clamps to the mapped range
        // if the request runs off the end of a region instead of hard-faulting.
        const ulong MaxSane = 2UL * 1024 * 1024 * 1024;
        if (destination < 0x1000 || destination >= CanonicalUserUpper || length > MaxSane)
        {
            Console.WriteLine("!!! CRITICAL: Bad Memset Call !!!");
            Console.WriteLine($"Called from RIP: 0x{ctx.Rip:X}");
            Console.WriteLine($"dst=0x{destination:X} val=0x{value:X2} len=0x{length:X}");
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        // A large clear fills the guest's host mapping in place (the same canonical alias the
        // memcpy import copies through): a native vector fill with the same write tracking as
        // TryWrite, instead of re-copying a staging chunk across it, which ran at a quarter of
        // the speed of a guest-side fill. A range this memory cannot hand out in place, or a
        // watched one, declines and the staged loop below writes the rest.
        var filledInPlace = 0UL;
        if (length >= InPlaceMemsetThreshold && InPlaceMemsetEnabled)
        {
            while (filledInPlace < length)
            {
                var take = (int)Math.Min(length - filledInPlace, MemsetInPlaceChunkSize);
                if (!ctx.Memory.TryFillInPlace(
                        destination + filledInPlace, take, value,
                        FillWithByte,
                        out var filled) ||
                    filled <= 0)
                {
                    break;
                }

                filledInPlace += (ulong)filled;
            }

            if (filledInPlace == length)
            {
                ctx[CpuRegister.Rax] = destination;
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }
        }

        // Rent may hand back a larger array than requested; only the first chunkLength
        // bytes are filled, so the loop must cap at chunkLength rather than chunk.Length.
        var chunkLength = (int)Math.Min(length - filledInPlace, (ulong)MemsetChunkSize);
        var chunk = value == 0 ? _zeroChunk : ArrayPool<byte>.Shared.Rent(chunkLength);
        if (value != 0)
        {
            chunk.AsSpan(0, chunkLength).Fill(value);
        }

        try
        {
            var remaining = length - filledInPlace;
            var cursor = destination + filledInPlace;
            while (remaining > 0)
            {
                var take = (int)Math.Min((ulong)chunkLength, remaining);
                if (!TryWriteCompat(ctx, cursor, chunk.AsSpan(0, take)))
                {
                    // Clamp oversized clears to the valid mapped prefix. Small
                    // inaccessible writes are tolerated for compatibility with
                    // titles that probe optional state during startup.
                    if (length <= 0x40)
                    {
                        var recoveryIndex = Interlocked.Increment(ref _inaccessibleMemsetRecoveryCount);
                        if (recoveryIndex <= 8)
                        {
                            Console.Error.WriteLine(
                                $"[LOADER][WARNING] memset inaccessible-dst recovery#{recoveryIndex}: rip=0x{ctx.Rip:X16} dst=0x{destination:X16} len=0x{length:X} val=0x{value:X2}");
                        }

                        ctx[CpuRegister.Rax] = destination;
                        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
                    }

                    var clampIndex = Interlocked.Increment(ref _inaccessibleMemsetRecoveryCount);
                    if (clampIndex <= 8)
                    {
                        Console.Error.WriteLine(
                            $"[LOADER][WARNING] memset clamped to mapped range#{clampIndex}: rip=0x{ctx.Rip:X16} " +
                            $"dst=0x{destination:X16} len=0x{length:X} written=0x{cursor - destination:X} val=0x{value:X2}");
                    }

                    ctx[CpuRegister.Rax] = destination;
                    return (int)OrbisGen2Result.ORBIS_GEN2_OK;
                }

                cursor += (ulong)take;
                remaining -= (ulong)take;
            }
        }
        finally
        {
            if (value != 0)
            {
                ArrayPool<byte>.Shared.Return(chunk);
            }
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "j4ViWNHEgww",
        ExportName = "strlen",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strlen(CpuContext ctx)
    {
        if (!TryReadCString(ctx, ctx[CpuRegister.Rdi], 1_048_576, out var bytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)bytes.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "5jNubw4vlAA",
        ExportName = "strnlen",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strnlen(CpuContext ctx)
    {
        var maxLength = ctx[CpuRegister.Rsi];
        if (!TryReadCString(ctx, ctx[CpuRegister.Rdi], maxLength, out var bytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)bytes.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "LHMrG7e8G78",
        ExportName = "wcsmisc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Wcslen(CpuContext ctx)
    {
        return WcslenCore(ctx, ctx[CpuRegister.Rdi]);
    }

    [SysAbiExport(
        Nid = "WkkeywLJcgU",
        ExportName = "wcslen",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int WcslenWkkey(CpuContext ctx)
    {
        return WcslenCore(ctx, ctx[CpuRegister.Rdi]);
    }

    private static int WcslenCore(CpuContext ctx, ulong address)
    {
        if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_WIDE"), "1", StringComparison.Ordinal))
        {
            Span<byte> probe = stackalloc byte[32];
            if (TryReadCompat(ctx, address, probe))
            {
                Console.Error.WriteLine(
                    $"[LOADER][TRACE] wcslen probe @0x{address:X16}: {Convert.ToHexString(probe).ToLowerInvariant()}");
            }
            else
            {
                Console.Error.WriteLine($"[LOADER][TRACE] wcslen probe @0x{address:X16}: <unreadable>");
            }
        }

        if (!TryReadWideCString(ctx, address, 1_048_576, out var units))
        {
            Console.Error.WriteLine($"[LOADER][WARN] wcslen: unreadable string at 0x{address:X16}");
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)units.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Ovb2dSJOAuE",
        ExportName = "strcmp",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strcmp(CpuContext ctx)
    {
        var left = ctx[CpuRegister.Rdi];
        var right = ctx[CpuRegister.Rsi];
        if (!TryCompareStrings(ctx, left, right, limit: ulong.MaxValue, out var compare))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)compare);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "fV2xHER+bKE",
        ExportName = "wcscoll",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Wcscoll(CpuContext ctx)
    {
        return WcscollCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi]);
    }

    [SysAbiExport(
        Nid = "pNtJdE3x49E",
        ExportName = "wcscmp",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Wcscmp(CpuContext ctx)
    {
        return WcscmpCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi]);
    }

    private static int WcscollCore(CpuContext ctx, ulong left, ulong right)
    {
        return WcscmpCore(ctx, left, right);
    }

    private static int WcscmpCore(CpuContext ctx, ulong left, ulong right)
    {
        if (!TryCompareWideStrings(ctx, left, right, limit: ulong.MaxValue, out var compare))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)compare);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "FM5NPnLqBc8",
        ExportName = "wcscpy",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int WcscpyFm5(CpuContext ctx)
    {
        return WcscpyCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi]);
    }

    private static int WcscpyCore(CpuContext ctx, ulong destination, ulong source)
    {
        if (source == 0)
        {
            var recoveryIndex = Interlocked.Increment(ref _nullWcscpyRecoveryCount);
            if (recoveryIndex <= 8)
            {
                Console.Error.WriteLine(
                    $"[LOADER][WARNING] wcscpy null-src recovery#{recoveryIndex}: rip=0x{ctx.Rip:X16} dst=0x{destination:X16}");
            }

            if (!TryWriteWideTerminator(ctx, destination))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = destination;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryReadWideCString(ctx, source, 1_048_576, out var units))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryWriteCompat(ctx, destination, EncodeWideUnitsWithTerminator(units)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "aesyjrHVWy4",
        ExportName = "strncmp",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strncmp(CpuContext ctx)
    {
        var left = ctx[CpuRegister.Rdi];
        var right = ctx[CpuRegister.Rsi];
        var limit = ctx[CpuRegister.Rdx];
        if (!TryCompareStrings(ctx, left, right, limit, out var compare))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)compare);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "0nV21JjYCH8",
        ExportName = "wcsncpy",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Wcsncpy(CpuContext ctx)
    {
        return WcsncpyCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx]);
    }

    [SysAbiExport(
        Nid = "E8wCoUEbfzk",
        ExportName = "wcsncmp",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Wcsncmp(CpuContext ctx)
    {
        return WcsncmpCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx]);
    }

    private static int WcsncmpCore(CpuContext ctx, ulong left, ulong right, ulong limit)
    {
        if (!TryCompareWideStrings(ctx, left, right, limit, out var compare))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)compare);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "eLdDw6l0-bU",
        ExportName = "snprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Snprintf(CpuContext ctx)
    {
        return SnprintfCore(ctx);
    }

    [SysAbiExport(
        Nid = "Q2V+iqvjgC0",
        ExportName = "vsnprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Vsnprintf(CpuContext ctx)
    {
        return VsnprintfCore(ctx);
    }

    [SysAbiExport(
        Nid = "nJz16JE1txM",
        ExportName = "swprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Swprintf(CpuContext ctx)
    {
        return SwprintfCore(ctx);
    }

    [SysAbiExport(
        Nid = "u0XOsuOmOzc",
        ExportName = "vswprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Vswprintf(CpuContext ctx)
    {
        return VswprintfCore(ctx);
    }

    [SysAbiExport(
        Nid = "Im55VJ-Bekc",
        ExportName = "swprintf_s",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int SwprintfS(CpuContext ctx)
    {
        return SwprintfCore(ctx);
    }

    [SysAbiExport(
        Nid = "oDoV9tyHTbA",
        ExportName = "vswprintf_s",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int VswprintfS(CpuContext ctx)
    {
        return VswprintfCore(ctx);
    }

    [SysAbiExport(
        Nid = "GMpvxPFW924",
        ExportName = "vprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Vprintf(CpuContext ctx)
    {
        var formatAddress = ctx[CpuRegister.Rdi];
        var vaListAddress = ctx[CpuRegister.Rsi];
        if (!TryReadCString(ctx, formatAddress, 1_048_576, out var formatBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        TryFormatBytesFromVaList(ctx, formatBytes, vaListAddress, out var rendered);
        Console.Write(Encoding.UTF8.GetString(rendered));
        ctx[CpuRegister.Rax] = unchecked((ulong)rendered.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "kiZSXIWd9vg",
        ExportName = "strcpy",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strcpy(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var source = ctx[CpuRegister.Rsi];
        if (!TryReadCString(ctx, source, 1_048_576, out var bytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var payload = new byte[bytes.Length + 1];
        bytes.CopyTo(payload.AsSpan());
        if (!TryWriteCompat(ctx, destination, payload))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "6f5f-qx4ucA",
        ExportName = "wcscpy_s",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int WcscpyS(CpuContext ctx)
    {
        return WcscpySCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx]);
    }

    [SysAbiExport(
        Nid = "6sJWiWSRuqk",
        ExportName = "strncpy",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strncpy(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var source = ctx[CpuRegister.Rsi];
        var count = (int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue);
        if (count < 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var payload = new byte[count];
        Span<byte> one = stackalloc byte[1];
        var copied = 0;
        while (copied < count)
        {
            if (!TryReadCompat(ctx, source + (ulong)copied, one))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            payload[copied] = one[0];
            copied++;
            if (one[0] == 0)
            {
                break;
            }
        }

        if (!TryWriteCompat(ctx, destination, payload))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Slmz4HMpNGs",
        ExportName = "wcsncpy_s",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int WcsncpyS(CpuContext ctx)
    {
        return WcsncpySCore(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx], ctx[CpuRegister.Rcx]);
    }

    private static int WcsncpyCore(CpuContext ctx, ulong destination, ulong source, ulong countValue)
    {
        var count = (int)Math.Min(countValue, int.MaxValue);
        if (count < 0 || count > (int.MaxValue / WideCharSize))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var payload = new byte[count * WideCharSize];
        if (count == 0)
        {
            ctx[CpuRegister.Rax] = destination;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        // Keep host-pointer reads page-bounded and copy several UTF-16 code
        // units per validation. Large scratch strings otherwise pay the host
        // address-validation and temporary-buffer cost once per character.
        const int maxReadBytes = 4096;
        var readBuffer = GC.AllocateUninitializedArray<byte>(
            Math.Min(maxReadBytes, payload.Length));
        var copied = 0;
        while (copied < count)
        {
            var sourceAddress = source + ((ulong)copied * WideCharSize);
            if (sourceAddress < source)
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var pageBytesRemaining = maxReadBytes -
                (int)(sourceAddress & (maxReadBytes - 1));
            var remainingBytes = (count - copied) * WideCharSize;
            var readBytes = Math.Min(
                readBuffer.Length,
                Math.Min(pageBytesRemaining, remainingBytes));
            readBytes &= ~(WideCharSize - 1);
            if (readBytes == 0 ||
                !TryReadCompat(ctx, sourceAddress, readBuffer.AsSpan(0, readBytes)))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            for (var offset = 0; offset < readBytes; offset += WideCharSize)
            {
                var unit = BinaryPrimitives.ReadUInt16LittleEndian(
                    readBuffer.AsSpan(offset, WideCharSize));
                if (unit == 0)
                {
                    // payload is zero-initialized, supplying wcsncpy padding.
                    copied = count;
                    break;
                }

                BinaryPrimitives.WriteUInt16LittleEndian(
                    payload.AsSpan((copied * WideCharSize) + offset, WideCharSize),
                    unit);
            }

            if (copied != count)
            {
                copied += readBytes / WideCharSize;
            }
        }

        if (!TryWriteCompat(ctx, destination, payload))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Ezzq78ZgHPs",
        ExportName = "wcschr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Wcschr(CpuContext ctx)
    {
        return WcschrCore(ctx, ctx[CpuRegister.Rdi], unchecked((ushort)ctx[CpuRegister.Rsi]));
    }

    private static int WcschrCore(CpuContext ctx, ulong address, ushort needle)
    {
        const int maxReadBytes = 4096;
        Span<byte> readBuffer = stackalloc byte[maxReadBytes];
        const ulong maxUnits = 1_048_576;
        for (ulong index = 0; index < maxUnits;)
        {
            var unitAddress = address + (index * WideCharSize);
            if (unitAddress < address)
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var remainingBytes = (maxUnits - index) * WideCharSize;
            var pageBytesRemaining = maxReadBytes -
                (int)(unitAddress & (maxReadBytes - 1));
            var readBytes = (int)Math.Min(
                (ulong)Math.Min(readBuffer.Length, pageBytesRemaining),
                remainingBytes);
            readBytes &= ~(WideCharSize - 1);
            if (readBytes == 0 ||
                !TryReadCompat(ctx, unitAddress, readBuffer[..readBytes]))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            for (var offset = 0; offset < readBytes; offset += WideCharSize)
            {
                var unit = BinaryPrimitives.ReadUInt16LittleEndian(
                    readBuffer.Slice(offset, WideCharSize));
                if (unit == needle)
                {
                    ctx[CpuRegister.Rax] = unitAddress + (ulong)offset;
                    return (int)OrbisGen2Result.ORBIS_GEN2_OK;
                }

                if (unit == 0)
                {
                    ctx[CpuRegister.Rax] = 0;
                    return (int)OrbisGen2Result.ORBIS_GEN2_OK;
                }
            }

            index += (ulong)(readBytes / WideCharSize);
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int WcscpySCore(CpuContext ctx, ulong destination, ulong destinationCount, ulong source)
    {
        if (destination == 0 || destinationCount == 0)
        {
            ctx[CpuRegister.Rax] = Einval;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (source == 0)
        {
            if (!TryZeroWideDestination(ctx, destination, destinationCount))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = Einval;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var probeLimit = Math.Min(destinationCount, 1_048_576UL);
        if (!TryReadWideCStringBounded(ctx, source, probeLimit, out var units, out var terminated))
        {
            _ = TryZeroWideDestination(ctx, destination, destinationCount);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!terminated || (ulong)units.Length + 1 > destinationCount)
        {
            if (!TryZeroWideDestination(ctx, destination, destinationCount))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = Erange;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryWriteCompat(ctx, destination, EncodeWideUnitsWithTerminator(units)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int WcsncpySCore(CpuContext ctx, ulong destination, ulong destinationCount, ulong source, ulong count)
    {
        if (destination == 0 || destinationCount == 0)
        {
            ctx[CpuRegister.Rax] = Einval;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (source == 0)
        {
            if (!TryZeroWideDestination(ctx, destination, destinationCount))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = Einval;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (count == 0)
        {
            if (!TryWriteWideTerminator(ctx, destination))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (count == ulong.MaxValue)
        {
            var copyLimit = Math.Min(destinationCount - 1, 1_048_576UL);
            if (!TryReadWideCStringBounded(ctx, source, copyLimit, out var truncatedUnits, out var terminated))
            {
                _ = TryZeroWideDestination(ctx, destination, destinationCount);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (!TryWriteCompat(ctx, destination, EncodeWideUnitsWithTerminator(truncatedUnits)))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = terminated ? 0UL : Struncate;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var boundedCount = Math.Min(count, 1_048_576UL);
        if (!TryReadWideCStringBounded(ctx, source, boundedCount, out var units, out var sourceTerminated))
        {
            _ = TryZeroWideDestination(ctx, destination, destinationCount);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var requiredUnits = sourceTerminated ? (ulong)units.Length + 1 : boundedCount + 1;
        if (requiredUnits > destinationCount)
        {
            if (!TryZeroWideDestination(ctx, destination, destinationCount))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = Erange;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryWriteCompat(ctx, destination, EncodeWideUnitsWithTerminator(units)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Q3VBxCXhUHs",
        ExportName = "memcpy",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Memcpy(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var source = ctx[CpuRegister.Rsi];
        var count = (int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue);
        if (count < 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        SharpEmu.HLE.GpuWriteRing.RecordHle(destination, (ulong)count, source, SharpEmu.HLE.GpuWriteRing.CopyKind, null);
        using var origin = SharpEmu.HLE.GpuMemory.GuestWriteOrigin.Enter(SharpEmu.HLE.GpuMemory.GuestWriteKind.Memcpy);
        // A copy writes guest memory without a store the slot trap can fault on: name it when it covers the slot.
        if (SharpEmu.HLE.GpuMemory.GuestSlotTrap.Armed && count > 0 &&
            SharpEmu.HLE.GpuMemory.GuestSlotTrap.TryFindCoveredSlot(destination, (ulong)count, out var trappedSlot))
        {
            Span<byte> incoming = stackalloc byte[8];
            var sourceSlot = source + (trappedSlot - destination);
            var bytes = ctx.Memory.TryRead(sourceSlot, incoming) ? Convert.ToHexString(incoming) : "unreadable";
            _ = ctx.TryReadUInt64(ctx[CpuRegister.Rsp], out var returnAddress);
            Console.Error.WriteLine(
                $"[LOADER][WARN] slot_trap HLE memcpy over 0x{trappedSlot:X16}: dest=0x{destination:X16} " +
                $"src=0x{source:X16} size=0x{count:X} bytes={bytes} caller=0x{returnAddress:X16} " +
                $"rbx=0x{ctx[CpuRegister.Rbx]:X16} rbp=0x{ctx[CpuRegister.Rbp]:X16}");
        }

        if (count > 0 && !ctx.Memory.TryCopy(destination, source, (ulong)count))
        {
            var payload = GC.AllocateUninitializedArray<byte>(count);
            if (!TryReadCompat(ctx, source, payload) || !TryWriteCompat(ctx, destination, payload))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "+P6FRGH4LfA",
        ExportName = "memmove",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Memmove(CpuContext ctx)
    {
        return Memcpy(ctx);
    }

    [SysAbiExport(
        Nid = "gQX+4GDQjpM",
        ExportName = "malloc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Malloc(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] =
            TryAllocateLibcHeap(ctx, ctx[CpuRegister.Rdi], DefaultLibcHeapAlignment, zeroFill: false, out var address)
                ? address
                : 0;
        TraceLibcAllocation(
            ctx,
            "malloc",
            size: ctx[CpuRegister.Rdi],
            alignment: DefaultLibcHeapAlignment,
            resultAddress: ctx[CpuRegister.Rax]);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "tIhsqj0qsFE",
        ExportName = "free",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Free(CpuContext ctx)
    {
        FreeLibcHeap(ctx[CpuRegister.Rdi]);
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "2X5agFjKxMc",
        ExportName = "calloc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Calloc(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] =
            TryMultiplyAllocationSize(ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], out var totalSize) &&
            TryAllocateLibcHeapCore(ctx, totalSize, DefaultLibcHeapAlignment, zeroFill: true, out var address)
                ? address
                : 0;
        TraceLibcAllocation(
            ctx,
            "calloc",
            size: ctx[CpuRegister.Rdi],
            count: ctx[CpuRegister.Rsi],
            alignment: DefaultLibcHeapAlignment,
            resultAddress: ctx[CpuRegister.Rax]);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Y7aJ1uydPMo",
        ExportName = "realloc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Realloc(CpuContext ctx)
    {
        var existingAddress = ctx[CpuRegister.Rdi];
        var requestedSize = ctx[CpuRegister.Rsi];

        if (existingAddress == 0)
        {
            ctx[CpuRegister.Rax] =
                TryAllocateLibcHeap(ctx, requestedSize, DefaultLibcHeapAlignment, zeroFill: false, out var freshAddress)
                    ? freshAddress
                    : 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (requestedSize == 0)
        {
            FreeLibcHeap(existingAddress);
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        ctx[CpuRegister.Rax] =
            TryReallocateLibcHeap(ctx, existingAddress, requestedSize, out var resizedAddress)
                ? resizedAddress
                : 0;
        TraceLibcAllocation(
            ctx,
            "realloc",
            size: requestedSize,
            existingAddress: existingAddress,
            resultAddress: ctx[CpuRegister.Rax]);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Ujf3KzMvRmI",
        ExportName = "memalign",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Memalign(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] =
            TryAllocateAlignedLibcHeap(
                ctx,
                alignmentValue: ctx[CpuRegister.Rdi],
                requestedSize: ctx[CpuRegister.Rsi],
                requireSizeMultiple: false,
                out var address)
                ? address
                : 0;
        TraceLibcAllocation(
            ctx,
            "memalign",
            size: ctx[CpuRegister.Rsi],
            alignment: ctx[CpuRegister.Rdi],
            resultAddress: ctx[CpuRegister.Rax]);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "2Btkg8k24Zg",
        ExportName = "aligned_alloc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int AlignedAlloc(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] =
            TryAllocateAlignedLibcHeap(
                ctx,
                alignmentValue: ctx[CpuRegister.Rdi],
                requestedSize: ctx[CpuRegister.Rsi],
                requireSizeMultiple: true,
                out var address)
                ? address
                : 0;
        TraceLibcAllocation(
            ctx,
            "aligned_alloc",
            size: ctx[CpuRegister.Rsi],
            alignment: ctx[CpuRegister.Rdi],
            resultAddress: ctx[CpuRegister.Rax]);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "cVSk9y8URbc",
        ExportName = "posix_memalign",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int PosixMemalign(CpuContext ctx)
    {
        var outPointerAddress = ctx[CpuRegister.Rdi];
        if (outPointerAddress == 0)
        {
            ctx[CpuRegister.Rax] = Einval;
            TraceLibcAllocation(
                ctx,
                "posix_memalign",
                size: ctx[CpuRegister.Rdx],
                alignment: ctx[CpuRegister.Rsi],
                existingAddress: outPointerAddress,
                resultAddress: 0,
                errorCode: Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryValidateAlignedAllocation(
                ctx[CpuRegister.Rsi],
                ctx[CpuRegister.Rdx],
                requireSizeMultiple: false,
                requirePointerSizedAlignment: true,
                out var alignment,
                out var requestedSize))
        {
            _ = TryWriteUInt64Compat(ctx, outPointerAddress, 0);
            ctx[CpuRegister.Rax] = Einval;
            TraceLibcAllocation(
                ctx,
                "posix_memalign",
                size: ctx[CpuRegister.Rdx],
                alignment: ctx[CpuRegister.Rsi],
                existingAddress: outPointerAddress,
                resultAddress: 0,
                errorCode: Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryAllocateLibcHeapCore(ctx, requestedSize, alignment, zeroFill: false, out var address))
        {
            _ = TryWriteUInt64Compat(ctx, outPointerAddress, 0);
            ctx[CpuRegister.Rax] = Enomem;
            TraceLibcAllocation(
                ctx,
                "posix_memalign",
                size: requestedSize,
                alignment: alignment,
                existingAddress: outPointerAddress,
                resultAddress: 0,
                errorCode: Enomem);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryWriteUInt64Compat(ctx, outPointerAddress, address))
        {
            FreeLibcHeap(address);
            ctx[CpuRegister.Rax] = Einval;
            TraceLibcAllocation(
                ctx,
                "posix_memalign",
                size: requestedSize,
                alignment: alignment,
                existingAddress: outPointerAddress,
                resultAddress: 0,
                errorCode: Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        ctx[CpuRegister.Rax] = 0;
        TraceLibcAllocation(
            ctx,
            "posix_memalign",
            size: requestedSize,
            alignment: alignment,
            existingAddress: outPointerAddress,
            resultAddress: address);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "DfivPArhucg",
        ExportName = "memcmp",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Memcmp(CpuContext ctx)
    {
        var left = ctx[CpuRegister.Rdi];
        var right = ctx[CpuRegister.Rsi];
        var count = (int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue);
        if (count < 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        Span<byte> leftByte = stackalloc byte[1];
        Span<byte> rightByte = stackalloc byte[1];
        for (var i = 0; i < count; i++)
        {
            if (!TryReadCompat(ctx, left + (ulong)i, leftByte) ||
                !TryReadCompat(ctx, right + (ulong)i, rightByte))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var diff = leftByte[0] - rightByte[0];
            if (diff != 0)
            {
                ctx[CpuRegister.Rax] = unchecked((ulong)diff);
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "QrZZdJ8XsX0",
        ExportName = "fputs",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Fputs(CpuContext ctx)
    {
        var textAddress = ctx[CpuRegister.Rdi];
        var stream = ctx[CpuRegister.Rsi];
        if (textAddress == 0)
        {
            ctx[CpuRegister.Rax] = unchecked((ulong)(-1L));
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, textAddress, MaxGuestStringLength, out var text))
        {
            ctx[CpuRegister.Rax] = unchecked((ulong)(-1L));
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        GuestConsoleOutput.Write(text, isError: stream == 0);

        ctx[CpuRegister.Rax] = unchecked((ulong)text.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "6c3rCVE-fTU",
        ExportName = "_open",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelOpenUnderscore(CpuContext ctx) => PosixOpen(ctx);

    internal static int KernelOpenCore(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var result = KernelOpenCoreInner(ctx);
        FileIoProfile.EndNoted(
            FileIoProfile.Op.Open,
            profile,
            failed: result != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return result;
    }

    private static int KernelOpenCoreInner(CpuContext ctx)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        var flags = unchecked((int)ctx[CpuRegister.Rsi]);
        // Not migratable to [GuestCString]: the local reader's TryReadCompat host-memory
        // fallback recovers paths in loader-mapped regions that ctx.Memory cannot see.
        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        FileIoProfile.NotePath(guestPath);

        return KernelOpenGuestPath(ctx, guestPath, flags);
    }

    private static int KernelOpenGuestPath(CpuContext ctx, string guestPath, int flags)
    {
        if (IsRandomDevicePath(guestPath) && (flags & O_DIRECTORY) == 0)
        {
            var randomFd = AllocateGuestFileDescriptor();
            if (randomFd < 0)
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EMFILE;
            }

            lock (_fdGate)
            {
                _randomDeviceDescriptors.Add(randomFd);
            }

            if (_logOpen)
            {
                LogOpenTrace($"_open random-device path='{guestPath}' flags=0x{flags:X8} fd={randomFd}");
            }
            ctx[CpuRegister.Rax] = unchecked((ulong)randomFd);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var hostPath = ResolveGuestPath(guestPath, out var readOnly);
        var access = ResolveOpenAccess(flags);
        var mode = ResolveOpenMode(flags, access);
        // A denied path (empty host path) must not reach FileStream, which would
        // throw an ArgumentException the catch below does not cover.
        if (string.IsNullOrEmpty(hostPath))
        {
            if (_logOpen)
            {
                LogOpenTrace($"_open denied path='{guestPath}' flags=0x{flags:X8}");
            }
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }
        try
        {
            if (readOnly && IsMutatingOpen(flags))
            {
                var exists = HostDirectoryExists(hostPath) || HostFileExists(hostPath);
                if (!exists && (flags & O_CREAT) == 0)
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
                if (exists && (flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL))
                    return KernelFileAlreadyExists;
                if (!exists || access != FileAccess.Read || (flags & O_TRUNC) != 0)
                    return KernelReadOnlyFileSystem;

                flags &= ~(O_CREAT | O_APPEND);
                mode = FileMode.Open;
            }

            if (access == FileAccess.Read && HostMovieBridge.IsSelfDecodedMovie(hostPath))
            {
                App0Archive.Extract(hostPath);
            }

            if (HostMovieBridge.ShouldSkipGuestMovie(hostPath))
            {
                if (_logOpen)
                {
                    LogOpenTrace(
                        "_open bink-skip path='" + guestPath + "' host='" + hostPath +
                        "' flags=0x" + flags.ToString("X8"));
                }
                Console.Error.WriteLine(
                    "[LOADER][INFO] Skipping Bink movie without a decoder: " +
                    Path.GetFileName(hostPath));
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }

            HostMovieBridge.BinkGuestCompletionShim binkCompletionShim = default;
            var observedBinkMovie = false;
            var useBinkCompletionShim = access == FileAccess.Read &&
                HostMovieBridge.TryTakeOverGuestMovie(
                    hostPath,
                    out binkCompletionShim,
                    out observedBinkMovie);

            if (IsMutatingOpen(flags) && IsReadOnlyGuestMutationPath(guestPath))
            {
                if (_logOpen)
                {
                    LogOpenTrace($"_open readonly path='{guestPath}' host='{hostPath}' flags=0x{flags:X8}");
                }
                // The app mounts are read-only filesystems: EROFS, as FreeBSD's
                // vn_open reports for a write open on an MNT_RDONLY mount.
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EROFS;
            }

            var wantsDirectory = (flags & O_DIRECTORY) != 0;
            var isDirectory = HostDirectoryExists(hostPath);
            if (isDirectory && (flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_ALREADY_EXISTS;
            }

            if (wantsDirectory || isDirectory)
            {
                if (!isDirectory)
                {
                    if (_logOpen)
                    {
                        LogOpenTrace($"_open miss path='{guestPath}' host='{hostPath}' flags=0x{flags:X8} directory=1");
                    }

                    // O_DIRECTORY on an existing non-directory is ENOTDIR.
                    return File.Exists(hostPath)
                        ? (int)OrbisGen2Result.ORBIS_GEN2_ERROR_ENOTDIR
                        : (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
                }

                if (access != FileAccess.Read || (flags & (O_CREAT | O_TRUNC | O_APPEND)) != 0)
                {
                    if (_logOpen)
                    {
                        LogOpenTrace($"_open invalid-dir path='{guestPath}' host='{hostPath}' flags=0x{flags:X8}");
                    }

                    // Opening a directory for writing is EISDIR.
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EISDIR;
                }

                var directoryFd = AllocateGuestFileDescriptor();
                if (directoryFd < 0)
                {
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EMFILE;
                }

                lock (_fdGate)
                {
                    _openDirectories[directoryFd] = new OpenDirectory
                    {
                        Path = hostPath,
                        GuestPath = NormalizeAbsoluteGuestPath(ApplyGuestWorkingDirectory(guestPath)),
                        Entries = EnumerateDirectoryEntries(hostPath),
                        NextIndex = 0
                    };
                }

                if (_logOpen)
                {
                    LogOpenTrace($"_open dir path='{guestPath}' host='{hostPath}' flags=0x{flags:X8} fd={directoryFd}");
                }
                ctx[CpuRegister.Rax] = unchecked((ulong)directoryFd);
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }

            Stream stream;
            if (access == FileAccess.Read && !IsMutatingOpen(flags) && !File.Exists(hostPath) &&
                App0Archive.OpenRead(hostPath) is { } archived)
            {
                stream = archived;
            }
            else if (access == FileAccess.Read && !IsMutatingOpen(flags) && App0FileOverlay.TryGet(hostPath, out var overlay))
            {
                stream = new App0OverlayFileStream(hostPath, GuestFileShare, overlay);
            }
            else
            {
                EnsureOpenParentDirectoryExists(guestPath, hostPath, flags);
                stream = new FileStream(hostPath, mode, access, GuestFileShare);
            }

            if ((flags & O_APPEND) != 0)
            {
                // O_APPEND belongs to the open file description: every write,
                // not just the first, goes to the current end of file.
                stream.Seek(0, SeekOrigin.End);
                _appendStreams.AddOrUpdate(stream, AppendMarker);
            }

            var fd = AllocateGuestFileDescriptor();
            if (fd < 0)
            {
                stream.Dispose();
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EMFILE;
            }

            lock (_fdGate)
            {
                _openFiles[fd] = stream;
                if (useBinkCompletionShim)
                {
                    _binkGuestCompletionShims[fd] = binkCompletionShim;
                }
                if (observedBinkMovie)
                {
                    _observedBinkGuestFiles[fd] = hostPath;
                }
            }

            if (useBinkCompletionShim)
            {
                if (_logOpen)
                {
                    LogOpenTrace(
                        "_open bink-host-shim path='" + guestPath + "' host='" + hostPath +
                        "' flags=0x" + flags.ToString("X8") + " fd=" + fd);
                }
            }

            if (IsMutatingOpen(flags))
            {
                InvalidateNegativeStatCacheForPathAndAncestors(guestPath);
                InvalidateAprFileSizeCache(hostPath);
            }

            if (_logOpen)
            {
                LogOpenTrace($"_open file path='{guestPath}' host='{hostPath}' flags=0x{flags:X8} fd={fd}");
            }
            ctx[CpuRegister.Rax] = unchecked((ulong)fd);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            if (ex is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
            }

            if (_logOpen)
            {
                LogOpenTrace($"_open fail path='{guestPath}' host='{hostPath}' flags=0x{flags:X8} ex={ex.GetType().Name}: {ex.Message}");
            }
            return KernelErrno.Sce(HostExceptionToErrno(ex));
        }
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Stream, object> _appendStreams = new();
    private static readonly object AppendMarker = new();

    private static bool IsAppendStream(Stream stream) => _appendStreams.TryGetValue(stream, out _);

    /// <summary>
    /// The errno a host filesystem exception stands for. A missing path is
    /// ENOENT, an existing one where creation was exclusive is EEXIST, a
    /// denied one EACCES, a too-long one ENAMETOOLONG; any other I/O failure
    /// is EIO rather than a misleading "not found".
    /// </summary>
    internal static int HostExceptionToErrno(Exception exception) => exception switch
    {
        FileNotFoundException or DirectoryNotFoundException => OrbisErrno.ENOENT,
        UnauthorizedAccessException => OrbisErrno.EACCES,
        PathTooLongException => OrbisErrno.ENAMETOOLONG,
        NotSupportedException => OrbisErrno.EINVAL,
        IOException io when IsHostAlreadyExists(io) => OrbisErrno.EEXIST,
        IOException io when IsHostNotEmpty(io) => OrbisErrno.ENOTEMPTY,
        _ => OrbisErrno.EIO,
    };

    // .NET surfaces errno-level detail only through HResult: on Unix it is
    // the raw errno for unmapped errors, on Windows the Win32 code.
    private static bool IsHostAlreadyExists(IOException exception)
    {
        var code = exception.HResult & 0xFFFF;
        return code is 17 or 80 or 183; // EEXIST, ERROR_FILE_EXISTS, ERROR_ALREADY_EXISTS
    }

    private static bool IsHostNotEmpty(IOException exception)
    {
        var code = exception.HResult & 0xFFFF;
        return code is 66 or 39 or 145; // BSD ENOTEMPTY, Linux ENOTEMPTY, ERROR_DIR_NOT_EMPTY
    }

    [SysAbiExport(
        Nid = "NNtFaKJbPt0",
        ExportName = "_close",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelCloseUnderscore(CpuContext ctx) => KernelCloseCore(ctx, unchecked((int)ctx[CpuRegister.Rdi]));

    [SysAbiExport(
        Nid = "bY-PO6JhzhQ",
        ExportName = "close",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixClose(CpuContext ctx)
    {
        var result = KernelCloseCore(ctx, unchecked((int)ctx[CpuRegister.Rdi]));
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result, notFoundErrno: Ebadf);
    }

    [SysAbiExport(
        Nid = "UK2Tl2DWUns",
        ExportName = "sceKernelClose",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelClose(CpuContext ctx) => KernelCloseCore(ctx, unchecked((int)ctx[CpuRegister.Rdi]));

    [SysAbiExport(
        Nid = "eV9wAD2riIA",
        ExportName = "sceKernelStat",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelStat(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var result = KernelStatInner(ctx);
        FileIoProfile.EndNoted(
            FileIoProfile.Op.Stat,
            profile,
            failed: result != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return result;
    }

    private static int KernelStatInner(CpuContext ctx) => KernelStatPath(ctx, followLinks: true);

    /// <summary>
    /// stat/lstat core: 0 or the SCE code of the errno.
    /// </summary>
    internal static int KernelStatPath(CpuContext ctx, bool followLinks)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        var statAddress = ctx[CpuRegister.Rsi];
        if (pathAddress == 0 || statAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        FileIoProfile.NotePath(guestPath);

        return KernelStatGuestPath(ctx, guestPath, statAddress, followLinks);
    }

    private static int KernelStatGuestPath(CpuContext ctx, string guestPath, ulong statAddress, bool followLinks = true)
    {
        if (guestPath.Length == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        var lengthErrno = GuestPathLengthErrno(guestPath);
        if (lengthErrno != 0)
        {
            return KernelErrno.Sce(lengthErrno);
        }

        if (IsRandomDevicePath(guestPath))
        {
            return TryWriteDeviceStat(ctx, statAddress, guestPath)
                ? (int)OrbisGen2Result.ORBIS_GEN2_OK
                : (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var hostPath = ResolveGuestPath(guestPath);
        var statCacheKey = GetNegativeStatCacheKey(guestPath);
        if (statCacheKey is not null && IsNegativeStatCached(statCacheKey))
        {
            LogUniqueStatTrace(guestPath, hostPath, found: false);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        var errno = string.IsNullOrEmpty(hostPath)
            ? OrbisErrno.ENOENT
            : StatHostPath(ctx, statAddress, hostPath, followLinks);
        if (errno != 0)
        {
            // Only a plain miss is remembered; ENOTDIR/ELOOP are not cached.
            if (statCacheKey is not null && errno == OrbisErrno.ENOENT)
            {
                AddNegativeStatCache(statCacheKey);
            }

            LogUniqueStatTrace(guestPath, hostPath, found: false);
            return KernelErrno.Sce(errno);
        }

        if (statCacheKey is not null)
        {
            RemoveNegativeStatCache(statCacheKey);
        }

        LogUniqueStatTrace(guestPath, hostPath, found: true);
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // Translates a failed raw Orbis kernel result into the libc/POSIX ABI:
    // return -1 with errno set. The raw sceKernel* implementations report the
    // 0x8002xxxx sentinel through the return value, but POSIX-named exports are
    // called by libc code that expects a negative result on failure. Leaking the
    // raw sentinel makes callers store it as a "valid" fd or handle and later
    // dereference it - the null-pointer access violation seen when Unity's
    // IL2CPP file layer probes an absent il2cpp.usym. fd-based calls pass
    // notFoundErrno=Ebadf; path-based calls leave the Enoent default.
    //
    // The errno is the one the SCE code encodes (0x80020000 | errno), through
    // the shared KernelErrno adapter. The only remap is ENOENT for fd-based
    // calls whose core still reports a missing fd as NOT_FOUND.
    private static int PosixFailure(CpuContext ctx, int orbisResult, int notFoundErrno = Enoent)
    {
        var errno = OrbisErrno.ToErrno(orbisResult, notFoundErrno);
        if (errno == Enoent)
        {
            errno = notFoundErrno;
        }

        return KernelErrno.Posix(ctx, errno);
    }

    [SysAbiExport(
        Nid = "E6ao34wPw+U",
        ExportName = "stat",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int PosixStat(CpuContext ctx)
    {
        var result = KernelStat(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result);
    }

    // POSIX open(2): translates a failed raw open into -1/errno. On success
    // KernelOpenCore already writes the fd into RAX (the import bridge
    // prefers a written RAX over the return value), so returning 0 is correct.
    public static int PosixOpen(CpuContext ctx)
    {
        var result = KernelOpenCore(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result);
    }

    // POSIX fstat(2): a bad fd maps to EBADF rather than the path-oriented ENOENT.
    public static int PosixFstat(CpuContext ctx)
    {
        var result = KernelFstat(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result, notFoundErrno: Ebadf);
    }

    [SysAbiExport(
        Nid = "gEpBkcwxUjw",
        ExportName = "sceKernelAprResolveFilepathsToIdsAndFileSizes",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAprResolveFilepathsToIdsAndFileSizes(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelAprResolveFilepathsToIdsAndFileSizesInner(ctx);
        FileIoProfile.End(
            FileIoProfile.Op.AprResolveIds,
            profile,
            bytes: unchecked((long)ctx[CpuRegister.Rsi]),
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelAprResolveFilepathsToIdsAndFileSizesInner(CpuContext ctx)
    {
        var pathListAddress = ctx[CpuRegister.Rdi];
        var count = ctx[CpuRegister.Rsi];
        var idsAddress = ctx[CpuRegister.Rdx];
        var sizesAddress = ctx[CpuRegister.Rcx];
        var errorIndexAddress = ctx[CpuRegister.R8];
        if (pathListAddress == 0 || count == 0 || sizesAddress == 0 || count > 1024)
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var roots = RootConfigurationToken();
        for (ulong i = 0; i < count; i++)
        {
            if (idsAddress != 0 &&
                !TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), uint.MaxValue))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (!TryResolveAprFilepath(ctx, pathListAddress, i, out var guestPath))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var hostPath = ResolveGuestPath(guestPath, roots);
            if (!TryGetAprFileSize(hostPath, out var fileSize))
            {
                // Stop at the first miss and report its index.
                // The caller can then use its normal file-open fallback.
                Console.Error.WriteLine(
                    $"[LOADER][WARN] sceKernelAprResolveFilepathsToIdsAndFileSizes: '{guestPath}' -> '{hostPath}' not found (index {i} of {count})");
                if (sizesAddress != 0 &&
                    !TryWriteUInt64Compat(ctx, sizesAddress + (i * sizeof(ulong)), 0))
                {
                    KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                if (errorIndexAddress != 0 &&
                    !TryWriteUInt32Compat(ctx, errorIndexAddress, (uint)i))
                {
                    KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                KernelRuntimeCompatExports.TrySetErrno(ctx, 2); // ENOENT
                ctx[CpuRegister.Rax] = ulong.MaxValue;
                return -1;
            }

            var fileId = AmprFileRegistry.RegisterAprResolvedPath(guestPath, hostPath);
            if (_logIo)
            {
                if (_logIo)
                {
                    LogIoTrace("apr_resolve", guestPath, $"host='{hostPath}' index={i} count={count} id=0x{fileId:X8} size={fileSize}");
                }
            }

            if (idsAddress != 0 &&
                !TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), fileId))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (!TryWriteUInt64Compat(ctx, sizesAddress + (i * sizeof(ulong)), fileSize))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }


    // WithPrefix sibling of sceKernelAprResolveFilepathsToIdsAndFileSizes.
    // Resource streamers resolve relative asset paths against a shared directory
    // prefix. Without HLE, every call returned the generic NOT_FOUND sentinel
    // and no asset received a real file id/size. Signature inferred from
    // observed guest registers (rdi=prefix, rsi=path list, rdx=count, rcx=ids,
    // r8=sizes, r9=error index): the no-prefix sibling's args shifted right by
    // one with a leading `const char* prefix`.
    [SysAbiExport(
        Nid = "w5fcCG+t31g",
        ExportName = "sceKernelAprResolveFilepathsWithPrefixToIdsAndFileSizes",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAprResolveFilepathsWithPrefixToIdsAndFileSizes(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelAprResolveFilepathsWithPrefixToIdsAndFileSizesInner(ctx);
        FileIoProfile.End(
            FileIoProfile.Op.AprResolveIds,
            profile,
            bytes: unchecked((long)ctx[CpuRegister.Rdx]),
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelAprResolveFilepathsWithPrefixToIdsAndFileSizesInner(CpuContext ctx)
    {
        var prefixAddress = ctx[CpuRegister.Rdi];
        var pathListAddress = ctx[CpuRegister.Rsi];
        var count = ctx[CpuRegister.Rdx];
        var idsAddress = ctx[CpuRegister.Rcx];
        var sizesAddress = ctx[CpuRegister.R8];
        var errorIndexAddress = ctx[CpuRegister.R9];
        if (pathListAddress == 0 || count == 0 || sizesAddress == 0 || count > 1024)
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var prefix = string.Empty;
        if (prefixAddress != 0)
        {
            _ = TryReadNullTerminatedUtf8(ctx, prefixAddress, MaxGuestStringLength, out prefix);
        }

        var roots = RootConfigurationToken();
        for (ulong i = 0; i < count; i++)
        {
            if (idsAddress != 0 &&
                !TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), uint.MaxValue))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (!TryResolveAprFilepath(ctx, pathListAddress, i, out var relativePath))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var guestPath = CombineAprPrefixedPath(prefix, relativePath);
            var hostPath = ResolveGuestPath(guestPath, roots);
            if (!TryGetAprFileSize(hostPath, out var fileSize))
            {
                if (_logIo)
                {
                    LogIoTrace("apr_resolve_with_prefix", guestPath, $"host='{hostPath}' index={i} count={count} result=not_found");
                }
                if (sizesAddress != 0 &&
                    !TryWriteUInt64Compat(ctx, sizesAddress + (i * sizeof(ulong)), 0))
                {
                    KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                if (errorIndexAddress != 0 &&
                    !TryWriteUInt32Compat(ctx, errorIndexAddress, (uint)i))
                {
                    KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                KernelRuntimeCompatExports.TrySetErrno(ctx, 2); // ENOENT
                ctx[CpuRegister.Rax] = ulong.MaxValue;
                return -1;
            }

            var fileId = AmprFileRegistry.RegisterAprResolvedPath(guestPath, hostPath);
            if (_logIo)
            {
                LogIoTrace("apr_resolve_with_prefix", guestPath, $"host='{hostPath}' index={i} count={count} id=0x{fileId:X8} size={fileSize}");
            }

            if (idsAddress != 0 &&
                !TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), fileId))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (!TryWriteUInt64Compat(ctx, sizesAddress + (i * sizeof(ulong)), fileSize))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // ForEach variant of the with-prefix resolver: (prefix, paths, count, ids,
    // sizes, results). Unlike the with-prefix resolver it does not stop at the
    // first miss: r9 is a per-path int32 results[] array that receives 0 or the
    // kernel error for each path, and the return value is the number of paths
    // that resolved.
    [SysAbiExport(
        Nid = "C+Khtbbx2g8",
        ExportName = "sceKernelAprResolveFilepathsWithPrefixToIdsAndFileSizesForEach",
        Target = Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAprResolveFilepathsWithPrefixToIdsAndFileSizesForEach(CpuContext ctx)
    {
        var prefixAddress = ctx[CpuRegister.Rdi];
        var pathListAddress = ctx[CpuRegister.Rsi];
        // A 32-bit argument: the upper half of RDX is not part of the count.
        var count = (uint)ctx[CpuRegister.Rdx];
        var idsAddress = ctx[CpuRegister.Rcx];
        var sizesAddress = ctx[CpuRegister.R8];
        var resultsAddress = ctx[CpuRegister.R9];
        if (pathListAddress == 0 || count == 0 || sizesAddress == 0 || count > 1024)
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var prefix = string.Empty;
        if (prefixAddress != 0 && !TryReadNullTerminatedUtf8(ctx, prefixAddress, MaxGuestStringLength, out prefix))
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var resolvedCount = 0;
        for (ulong i = 0; i < count; i++)
        {
            if (!TryResolveAprFilepath(ctx, pathListAddress, i, out var relativePath))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var guestPath = CombineAprPrefixedPath(prefix, relativePath);
            var hostPath = ResolveGuestPath(guestPath);
            uint fileId;
            ulong fileSize;
            int result;
            if (TryGetAprFileSize(hostPath, out fileSize))
            {
                fileId = AmprFileRegistry.RegisterAprResolvedPath(guestPath, hostPath);
                result = (int)OrbisGen2Result.ORBIS_GEN2_OK;
                resolvedCount++;
                LogIoTrace("apr_resolve_with_prefix_foreach", guestPath, $"host='{hostPath}' index={i} count={count} id=0x{fileId:X8} size={fileSize}");
            }
            else
            {
                fileId = uint.MaxValue;
                fileSize = 0;
                result = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
                LogIoTrace("apr_resolve_with_prefix_foreach", guestPath, $"host='{hostPath}' index={i} count={count} result=not_found");
            }

            if ((idsAddress != 0 &&
                 !TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), fileId)) ||
                !TryWriteUInt64Compat(ctx, sizesAddress + (i * sizeof(ulong)), fileSize) ||
                (resultsAddress != 0 &&
                 !TryWriteUInt32Compat(ctx, resultsAddress + (i * sizeof(int)), unchecked((uint)result))))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = (ulong)resolvedCount;
        return resolvedCount;
    }

    private static string CombineAprPrefixedPath(string prefix, string relative)
    {
        if (string.IsNullOrEmpty(prefix))
        {
            return relative;
        }

        if (string.IsNullOrEmpty(relative))
        {
            return prefix;
        }

        return $"{prefix.TrimEnd('/')}/{relative.TrimStart('/')}";
    }

    // The IDs-only sibling of sceKernelAprResolveFilepathsToIdsAndFileSizes.
    // Games that stream via AMPR APR call this to turn asset paths into file
    // IDs, then hand those IDs to sceAmprAprCommandBufferReadFile. Without it
    // the paths never register in AmprFileRegistry, so every subsequent
    // ReadFile fails with NOT_FOUND and the streaming pipeline stalls forever.
    // Signature: (const char* const* paths, uint32_t count, uint32_t* ids,
    // uint32_t* errorIndex).
    [SysAbiExport(
        Nid = "WT-5NKy42fw",
        ExportName = "sceKernelAprResolveFilepathsToIds",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAprResolveFilepathsToIds(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelAprResolveFilepathsToIdsInner(ctx);
        FileIoProfile.End(
            FileIoProfile.Op.AprResolveIds,
            profile,
            bytes: unchecked((long)ctx[CpuRegister.Rsi]),
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelAprResolveFilepathsToIdsInner(CpuContext ctx)
    {
        var pathListAddress = ctx[CpuRegister.Rdi];
        var count = ctx[CpuRegister.Rsi];
        var idsAddress = ctx[CpuRegister.Rdx];
        var errorIndexAddress = ctx[CpuRegister.Rcx];
        if (pathListAddress == 0 || count == 0 || idsAddress == 0 || count > 1024)
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var roots = RootConfigurationToken();
        for (ulong i = 0; i < count; i++)
        {
            if (!TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), uint.MaxValue))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (!TryResolveAprFilepath(ctx, pathListAddress, i, out var guestPath))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var hostPath = ResolveGuestPath(guestPath, roots);
            if (!TryGetAprFileSize(hostPath, out _))
            {
                if (_logIo)
                {
                    LogIoTrace("apr_resolve_ids", guestPath, $"host='{hostPath}' index={i} count={count} result=not_found");
                }
                if (errorIndexAddress != 0 &&
                    !TryWriteUInt32Compat(ctx, errorIndexAddress, (uint)i))
                {
                    KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                KernelRuntimeCompatExports.TrySetErrno(ctx, 2);
                ctx[CpuRegister.Rax] = ulong.MaxValue;
                return -1;
            }

            var fileId = AmprFileRegistry.RegisterAprResolvedPath(guestPath, hostPath);
            if (_logIo)
            {
                LogIoTrace("apr_resolve_ids", guestPath, $"host='{hostPath}' index={i} count={count} id=0x{fileId:X8}");
            }

            if (!TryWriteUInt32Compat(ctx, idsAddress + (i * sizeof(uint)), fileId))
            {
                KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // Stat an AMPR APR file by the id returned from sceKernelAprResolveFilepathsToIds.
    // Games call this after resolving ids to learn each asset's size before
    // issuing the streaming read. When it is missing the guest gets no size back
    // and dereferences a null result pointer (observed SIGSEGV write to 0x0 in
    // Void Terrarium). Signature: (SceKernelAprFileId id, SceKernelStat* stat).
    [SysAbiExport(
        Nid = "ApkYaHb8Sek",
        ExportName = "sceKernelAprGetFileStat",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAprGetFileStat(CpuContext ctx)
    {
        var fileId = unchecked((uint)ctx[CpuRegister.Rdi]);
        var statAddress = ctx[CpuRegister.Rsi];
        if (statAddress == 0)
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!AmprFileRegistry.TryGetHostPath(fileId, out var hostPath))
        {
            if (_logIo)
            {
                LogIoTrace("apr_get_file_stat", $"id=0x{fileId:X8}", "result=id_not_registered");
            }
            KernelRuntimeCompatExports.TrySetErrno(ctx, 2);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!TryWriteHostPathStat(ctx, statAddress, hostPath))
        {
            if (_logIo)
            {
                LogIoTrace("apr_get_file_stat", hostPath, $"id=0x{fileId:X8} result=not_found");
            }
            KernelRuntimeCompatExports.TrySetErrno(ctx, 2);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (_logIo)
        {
            LogIoTrace("apr_get_file_stat", hostPath, $"id=0x{fileId:X8}");
        }
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // Signature: (SceKernelAprFileId id, uint64_t* size). Callers size their read buffer from the
    // answer and may pass an uninitialized slot, so the size must always be written on success.
    [SysAbiExport(
        Nid = "WvEu7yl3Ivg",
        ExportName = "sceKernelAprGetFileSize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAprGetFileSize(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelAprGetFileSizeInner(ctx);
        FileIoProfile.End(
            FileIoProfile.Op.AprFileStat,
            profile,
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelAprGetFileSizeInner(CpuContext ctx)
    {
        var fileId = unchecked((uint)ctx[CpuRegister.Rdi]);
        var sizeAddress = ctx[CpuRegister.Rsi];
        if (sizeAddress == 0)
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Einval);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!AmprFileRegistry.TryGetHostPath(fileId, out var hostPath))
        {
            if (_logIo)
            {
                LogIoTrace("apr_get_file_size", $"id=0x{fileId:X8}", "result=id_not_registered");
            }
            KernelRuntimeCompatExports.TrySetErrno(ctx, 2);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!TryGetAprFileSize(hostPath, out var size))
        {
            if (_logIo)
            {
                LogIoTrace("apr_get_file_size", hostPath, $"id=0x{fileId:X8} result=not_found");
            }
            KernelRuntimeCompatExports.TrySetErrno(ctx, 2);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!TryWriteUInt64Compat(ctx, sizeAddress, size))
        {
            KernelRuntimeCompatExports.TrySetErrno(ctx, Efault);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (_logIo)
        {
            LogIoTrace("apr_get_file_size", hostPath, $"id=0x{fileId:X8} size={size}");
        }
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "kBwCPsYX-m4",
        ExportName = "sceKernelFstat",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelFstat(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelFstatInner(ctx);
        FileIoProfile.End(
            FileIoProfile.Op.Fstat,
            profile,
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelFstatInner(CpuContext ctx)
    {
        var fd = unchecked((int)ctx[CpuRegister.Rdi]);
        var statAddress = ctx[CpuRegister.Rsi];
        if (statAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryWriteOpenDescriptorStat(ctx, fd, statAddress))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "AUXVxWeJU-A",
        ExportName = "sceKernelUnlink",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelUnlink(CpuContext ctx)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        if (pathAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var hostPath = ResolveGuestPath(guestPath, out var readOnly);
        if (readOnly && hostPath.Length != 0)
        {
            if (_logOpen)
            {
                LogOpenTrace($"unlink readonly path='{guestPath}' host='{hostPath}'");
            }
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EROFS;
        }

        try
        {
            if (Directory.Exists(hostPath))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_PERMISSION_DENIED;
            }

            if (!File.Exists(hostPath))
            {
                AddNegativeStatCacheForGuestPath(guestPath);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }

            var dying = GuestFileModes.Dying(hostPath);
            File.Delete(hostPath);
            GuestFileModes.Forget(dying);
            InvalidateNegativeStatCacheForPathAndAncestors(guestPath);
            InvalidateAprFileSizeCache(hostPath);
            AddNegativeStatCacheForGuestPath(guestPath);
            if (_logOpen)
            {
                LogOpenTrace($"unlink path='{guestPath}' host='{hostPath}'");
            }
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            if (ex is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
            }

            return KernelErrno.Sce(HostExceptionToErrno(ex));
        }
    }

    [SysAbiExport(
        Nid = "VAzswvTOCzI",
        ExportName = "unlink",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixUnlink(CpuContext ctx)
    {
        var result = KernelUnlink(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result);
    }

    private static int PosixPathResult(CpuContext ctx, int result) =>
        result == 0 ? 0 : PosixFailure(ctx, result);

    [SysAbiExport(
        Nid = "1-LFLmRFxxM",
        ExportName = "sceKernelMkdir",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMkdir(CpuContext ctx)
    {
        const int kernelEexist = unchecked((int)0x80020011);
        var pathAddress = ctx[CpuRegister.Rdi];
        if (pathAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (string.Equals(guestPath, "/", StringComparison.Ordinal))
        {
            return ctx.SetReturn(kernelEexist);
        }

        var hostPath = ResolveGuestPath(guestPath, out var readOnly);
        if (readOnly && hostPath.Length != 0)
        {
            if (_logOpen)
            {
                LogOpenTrace($"mkdir readonly path='{guestPath}' host='{hostPath}'");
            }
            return HostFileExists(hostPath) || HostDirectoryExists(hostPath) ? KernelFileAlreadyExists : KernelReadOnlyFileSystem;
        }

        try
        {
            if (File.Exists(hostPath) || Directory.Exists(hostPath))
            {
                return ctx.SetReturn(kernelEexist);
            }

            var parentDirectory = Path.GetDirectoryName(hostPath);
            if (string.IsNullOrWhiteSpace(parentDirectory) || !Directory.Exists(parentDirectory))
            {
                // A parent that exists as a file is ENOTDIR, a missing one ENOENT.
                return !string.IsNullOrWhiteSpace(parentDirectory) && File.Exists(parentDirectory)
                    ? (int)OrbisGen2Result.ORBIS_GEN2_ERROR_ENOTDIR
                    : (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }

            Directory.CreateDirectory(hostPath);
            if (!Directory.Exists(hostPath))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }

            InvalidateNegativeStatCacheForPathAndAncestors(guestPath);
            if (_logOpen)
            {
                LogOpenTrace($"mkdir path='{guestPath}' host='{hostPath}'");
            }
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            if (ex is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
            }

            return KernelErrno.Sce(HostExceptionToErrno(ex));
        }
    }

    // mkdir(path, mode): -1 + errno.
    [SysAbiExport(
        Nid = "JGMio+21L4c",
        ExportName = "mkdir",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixMkdir(CpuContext ctx)
    {
        var result = KernelMkdir(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result);
    }

    // rmdir(path): -1 + errno.
    [SysAbiExport(
        Nid = "c7ZnT7V1B98",
        ExportName = "rmdir",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixRmdir(CpuContext ctx)
    {
        var result = KernelRmdir(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result);
    }

    [SysAbiExport(
        Nid = "naInUjYt3so",
        ExportName = "sceKernelRmdir",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelRmdir(CpuContext ctx)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        if (pathAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var hostPath = ResolveGuestPath(guestPath, out var readOnly);
        if ((readOnly && hostPath.Length != 0) || IsReadOnlyGuestMutationPath(guestPath))
        {
            if (_logOpen)
            {
                LogOpenTrace($"rmdir readonly path='{guestPath}' host='{hostPath}'");
            }
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EROFS;
        }

        try
        {
            if (!Directory.Exists(hostPath))
            {
                if (File.Exists(hostPath))
                {
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_ENOTDIR;
                }

                AddNegativeStatCacheForGuestPath(guestPath);
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }

            if (Directory.EnumerateFileSystemEntries(hostPath).Any())
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_ENOTEMPTY;
            }

            var dying = GuestFileModes.Dying(hostPath);
            Directory.Delete(hostPath, recursive: false);
            GuestFileModes.Forget(dying);
            InvalidateNegativeStatCacheForPathAndAncestors(guestPath);
            AddNegativeStatCacheForGuestPath(guestPath);
            if (_logOpen)
            {
                LogOpenTrace($"rmdir path='{guestPath}' host='{hostPath}'");
            }
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            if (ex is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
            }

            return KernelErrno.Sce(HostExceptionToErrno(ex));
        }
    }


    // Windows file times start in 1601; other hosts record any time a timeval converts to.
    private static readonly DateTime EarliestHostFileTime =
        OperatingSystem.IsWindows() ? DateTime.FromFileTimeUtc(0) : DateTime.MinValue;

    // A utimes timeval holds microseconds in 0..999999 and seconds a DateTimeOffset can represent, the last second of
    // year 9999 included, at a time the host can record.
    internal static bool TryConvertUtimesTimeval(long seconds, long microseconds, out DateTime time)
    {
        time = default;
        if (microseconds is < 0 or >= 1_000_000 ||
            seconds < DateTimeOffset.MinValue.ToUnixTimeSeconds() ||
            seconds > DateTimeOffset.MaxValue.ToUnixTimeSeconds())
        {
            return false;
        }

        time = DateTimeOffset.FromUnixTimeSeconds(seconds).AddTicks(microseconds * 10).UtcDateTime;
        if (time < EarliestHostFileTime)
        {
            return false;
        }

        // A host file system that clamps a time outside its range would hand the guest back a different time than
        // it set; such a time is refused instead (the callers answer EINVAL).
        if (HostFileTimes.Current is { } range &&
            !range.Contains(seconds * 1_000_000 + microseconds))
        {
            Interlocked.Increment(ref _fileTimesOutsideHostRange);
            Console.Error.WriteLine(
                $"[LOADER][WARN] utimes: {seconds}.{microseconds:D6} s is outside the host file system's time range; returning EINVAL.");
            time = default;
            return false;
        }

        return true;
    }

    private static long _fileTimesOutsideHostRange;

    /// <summary>utimes and futimes requests refused because the host would have clamped the time.</summary>
    internal static long FileTimesOutsideHostRange => Interlocked.Read(ref _fileTimesOutsideHostRange);

    private static int KernelCloseCore(CpuContext ctx, int fd)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelCloseCoreInner(ctx, fd);
        if (outcome == (int)OrbisGen2Result.ORBIS_GEN2_OK && fd > 2)
        {
            KernelEventQueueCompatExports.OnDescriptorClosed(fd);
        }

        FileIoProfile.End(
            FileIoProfile.Op.Close,
            profile,
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelCloseCoreInner(CpuContext ctx, int fd)
    {
        if (fd is 0 or 1 or 2)
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (KernelEventQueueCompatExports.TryCloseKqueueDescriptor(fd) || TryCloseJitSharedMemory(fd))
        {
            ReleaseGuestFileDescriptor(fd);
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (KernelSocketCompatExports.TryCloseSocketFd(fd))
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        Stream? stream;
        var notifyBinkClose = false;
        string? observedBinkPath = null;
        lock (_fdGate)
        {
            if (_randomDeviceDescriptors.Remove(fd))
            {
                ReleaseGuestFileDescriptor(fd);
                ctx[CpuRegister.Rax] = 0;
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }
            else if (_openFiles.Remove(fd, out stream))
            {
                ReleaseGuestFileDescriptor(fd);
                if (IsStreamSharedLocked(stream, fd))
                {
                    // Another descriptor still owns this open file description.
                    ForgetPreadStream(fd);
                    ctx[CpuRegister.Rax] = 0;
                    return (int)OrbisGen2Result.ORBIS_GEN2_OK;
                }

                _binkGuestCompletionShims.Remove(fd);
                if (_observedBinkGuestFiles.Remove(fd, out observedBinkPath))
                {
                    notifyBinkClose = !_observedBinkGuestFiles.Values.Any(path =>
                        string.Equals(
                            path,
                            observedBinkPath,
                            StringComparison.OrdinalIgnoreCase));
                }
            }
            else if (_openDirectories.Remove(fd))
            {
                ReleaseGuestFileDescriptor(fd);
                ctx[CpuRegister.Rax] = 0;
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }
            else
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }
        }

        if (notifyBinkClose)
        {
            HostMovieBridge.NotifyGuestMovieClosed(observedBinkPath!);
        }

        // The read-ahead tracker is keyed by guest fd, which is handed out
        // again after a close; a stale entry would hint on an unrelated file.
        ForgetPreadStream(fd);
        stream.Dispose();
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "DRuBt2pvICk",
        ExportName = "_read",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelReadUnderscore(CpuContext ctx)
    {
        var profile = FileIoProfile.Begin();
        var result = KernelReadUnderscoreInner(ctx);
        FileIoProfile.EndNoted(
            FileIoProfile.Op.Read,
            profile,
            bytes: result == (int)OrbisGen2Result.ORBIS_GEN2_OK
                ? unchecked((long)ctx[CpuRegister.Rax])
                : 0,
            failed: result != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return result;
    }

    private static int KernelReadUnderscoreInner(CpuContext ctx)
    {
        var fd = unchecked((int)ctx[CpuRegister.Rdi]);
        var bufferAddress = ctx[CpuRegister.Rsi];
        var requested = (int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue);
        if (requested < 0 || (requested > 0 && bufferAddress == 0))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (requested == 0 || fd == 0)
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        bool isRandomDevice;
        lock (_fdGate)
        {
            isRandomDevice = _randomDeviceDescriptors.Contains(fd);
        }

        if (isRandomDevice)
        {
            var randomBytes = GC.AllocateUninitializedArray<byte>(requested);
            RandomNumberGenerator.Fill(randomBytes);
            if (!ctx.Memory.TryWrite(bufferAddress, randomBytes))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            ctx[CpuRegister.Rax] = unchecked((ulong)requested);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (KernelSocketCompatExports.TryReadSocketFd(
                ctx,
                fd,
                bufferAddress,
                requested,
                out var socketBytesRead,
                out var socketReadError))
        {
            if (socketReadError != OrbisGen2Result.ORBIS_GEN2_OK)
            {
                return (int)socketReadError;
            }

            ctx[CpuRegister.Rax] = socketBytesRead;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        Stream? stream;
        HostMovieBridge.BinkGuestCompletionShim completionShim = default;
        var useBinkCompletionShim = false;
        lock (_fdGate)
        {
            _openFiles.TryGetValue(fd, out stream);
            useBinkCompletionShim = _binkGuestCompletionShims.TryGetValue(fd, out completionShim);
        }

        if (stream is null)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!stream.CanRead)
        {
            // O_WRONLY descriptor or a pipe's write end.
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EBADF;
        }

        if (stream is GuestPipeEndStream pipeEnd)
        {
            // O_NONBLOCK (fcntl/ioctl FIONBIO) returns EAGAIN on an empty pipe.
            return ReadGuestPipe(ctx, pipeEnd, bufferAddress, requested);
        }

        FileIoProfile.NotePath(OpenFileName(stream));

        // A host movie watchdog may have closed the decoder while the guest
        // still owns its Bink file descriptor. Return EOF so the guest closes
        // that descriptor and proceeds to the next movie instead of waiting
        // forever on a stale native decoder.
        if (HostMovieBridge.ShouldForceGuestMovieEof(OpenFileName(stream)))
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        long positionBefore;
        long positionAfter;
        // The file is read straight into the guest's host mapping when it hands the range
        // out in place; otherwise through a pooled staging buffer. A fresh array per call put
        // every large read on the LOH. The Bink shim patches the bytes before the guest sees
        // them, so it always stages.
        byte[]? buffer = null;
        var asked = Media.MoviePlaybackTrace.Shared is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
        int read;
        try
        {
            // The open file description's offset is shared by every thread and
            // every dup of this fd: position, read and advance are one step.
            lock (stream)
            {
                try
                {
                    positionBefore = stream.CanSeek ? stream.Position : -1;
                }
                catch (IOException)
                {
                    positionBefore = -1;
                }

                using var origin = SharpEmu.HLE.GpuMemory.GuestWriteOrigin.Enter(SharpEmu.HLE.GpuMemory.GuestWriteKind.FileRead);
                if (useBinkCompletionShim ||
                    !ctx.Memory.TryFillInPlace(bufferAddress, requested, stream,
                        static (source, destination) => source.Read(destination), out read))
                {
                    buffer = ArrayPool<byte>.Shared.Rent(requested);
                    read = stream.Read(buffer, 0, requested);
                }

                try
                {
                    positionAfter = stream.CanSeek ? stream.Position : -1;
                }
                catch (IOException)
                {
                    positionAfter = -1;
                }
            }

            if (read > 0 && useBinkCompletionShim)
            {
                // The patched NumFrames field is what tells the guest "this
                // movie is fully consumed" - hold that specific read until the
                // host has actually finished showing it, so guest-side game
                // logic can't race ahead of what's still on screen.
                if (completionShim.Patch(positionBefore, buffer.AsSpan(0, read)))
                {
                    HostMovieBridge.WaitForHostPlaybackToFinish(OpenFileName(stream));
                }
            }
            SharpEmu.HLE.GuestLoadProgress.NoteFileRead(read);
            if (read > 0 && SharpEmu.HLE.GpuWriteRing.HleEnabled)
            {
                SharpEmu.HLE.GpuWriteRing.RecordHle(bufferAddress, (ulong)read, unchecked((ulong)positionBefore), "hle:read", OpenFileName(stream));
            }

            if (read > 0 && buffer is not null && !ctx.Memory.TryWrite(bufferAddress, buffer.AsSpan(0, read)))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (read > 0 && positionBefore >= 0)
            {
                Media.MoviePlaybackTrace.Shared?.Read("read", OpenFileName(stream), (ulong)positionBefore, (ulong)read, bufferAddress, 0, asked, ctx.Memory.TryRead);
            }

            if (_logIo)
            {
                // Read in place, the bytes are only in guest memory.
                var preview = buffer ?? new byte[Math.Clamp(read, 0, 64)];
                if (buffer is null && preview.Length > 0 && !ctx.Memory.TryRead(bufferAddress, preview))
                {
                    preview = [];
                }

                var previewCount = Math.Min(read, preview.Length);
                LogIoTrace(
                    "read",
                    OpenFileName(stream),
                    $"fd={fd} req={requested} read={read} pos={positionBefore}->{positionAfter} preview='{PreviewIoBytes(preview, previewCount, 64)}' hex={PreviewIoHex(preview, previewCount, 32)} guest_tail={PreviewGuestHex(ctx, bufferAddress + (ulong)Math.Max(read, 0), 32)}");
            }

            ctx[CpuRegister.Rax] = unchecked((ulong)read);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }
        finally
        {
            if (buffer is not null)
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }
        }
    }

    [SysAbiExport(
        Nid = "AqBioC2vF3I",
        ExportName = "read",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixRead(CpuContext ctx)
    {
        // On success KernelReadUnderscore writes the byte count into RAX, which
        // the import bridge prefers over this return value.
        var result = KernelReadUnderscore(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result, notFoundErrno: Ebadf);
    }

    [SysAbiExport(
        Nid = "Cg4srZ6TKbU",
        ExportName = "sceKernelRead",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelRead(CpuContext ctx) => KernelReadUnderscore(ctx);

    [SysAbiExport(
        Nid = "Oy6IpwgtYOk",
        ExportName = "lseek",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixLseek(CpuContext ctx)
    {
        var result = KernelLseekCore(
            unchecked((int)ctx[CpuRegister.Rdi]),
            unchecked((long)ctx[CpuRegister.Rsi]),
            unchecked((int)ctx[CpuRegister.Rdx]),
            out var position);

        if (result != OrbisGen2Result.ORBIS_GEN2_OK)
        {
            ctx[CpuRegister.Rax] = ulong.MaxValue;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)position);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "oib76F-12fk",
        ExportName = "sceKernelLseek",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelLseek(CpuContext ctx)
    {
        var result = KernelLseekCore(
            unchecked((int)ctx[CpuRegister.Rdi]),
            unchecked((long)ctx[CpuRegister.Rsi]),
            unchecked((int)ctx[CpuRegister.Rdx]),
            out var position);

        if (result != OrbisGen2Result.ORBIS_GEN2_OK)
        {
            return (int)result;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)position);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "taRWhTJFTgE",
        ExportName = "sceKernelGetdirentries",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetdirentries(CpuContext ctx)
    {
        return KernelGetdirentriesCore(
            ctx,
            unchecked((int)ctx[CpuRegister.Rdi]),
            ctx[CpuRegister.Rsi],
            unchecked((int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue)),
            ctx[CpuRegister.Rcx]);
    }

    [SysAbiExport(
        Nid = "j2AIqSqJP0w",
        ExportName = "sceKernelGetdents",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetdents(CpuContext ctx)
    {
        return KernelGetdirentriesCore(
            ctx,
            unchecked((int)ctx[CpuRegister.Rdi]),
            ctx[CpuRegister.Rsi],
            unchecked((int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue)),
            0);
    }

    private static OrbisGen2Result KernelLseekCore(int fd, long offset, int whence, out long position)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelLseekCoreInner(fd, offset, whence, out position);
        FileIoProfile.End(
            FileIoProfile.Op.Lseek,
            profile,
            failed: outcome != OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static OrbisGen2Result KernelLseekCoreInner(int fd, long offset, int whence, out long position)
    {
        position = -1;

        Stream? stream;
        lock (_fdGate)
        {
            _openFiles.TryGetValue(fd, out stream);
        }

        if (stream is null)
        {
            if (_logIo)
            {
                LogIoTrace("lseek", $"fd:{fd}", $"offset={offset} whence={whence} result=badfd");
            }
            return OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (stream is GuestPipeEndStream)
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_ESPIPE;
        }

        SeekOrigin origin;
        switch (whence)
        {
            case SeekSet:
                origin = SeekOrigin.Begin;
                break;
            case SeekCur:
                origin = SeekOrigin.Current;
                break;
            case SeekEnd:
                origin = SeekOrigin.End;
                break;
            default:
                if (_logIo)
                {
                    LogIoTrace("lseek", OpenFileName(stream), $"fd={fd} offset={offset} whence={whence} result=invalid_whence");
                }
                return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        try
        {
            lock (stream)
            {
                position = stream.Seek(offset, origin);
            }
        }
        catch (IOException ex)
        {
            if (_logIo)
            {
                LogIoTrace("lseek", OpenFileName(stream), $"fd={fd} offset={offset} whence={whence} result=io_error ex={ex.Message}");
            }
            return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }
        catch (ArgumentException ex)
        {
            if (_logIo)
            {
                LogIoTrace("lseek", OpenFileName(stream), $"fd={fd} offset={offset} whence={whence} result=invalid ex={ex.Message}");
            }
            return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (_logIo)
        {
            LogIoTrace("lseek", OpenFileName(stream), $"fd={fd} offset={offset} whence={whence} pos={position}");
        }
        return OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "FxVZqBAA7ks",
        ExportName = "_write",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelWriteUnderscore(CpuContext ctx)
    {
        var fd = unchecked((int)ctx[CpuRegister.Rdi]);
        var bufferAddress = ctx[CpuRegister.Rsi];
        var requested = (int)Math.Min(ctx[CpuRegister.Rdx], int.MaxValue);
        if (requested < 0 || (requested > 0 && bufferAddress == 0))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var payload = requested == 0
            ? Array.Empty<byte>()
            : GC.AllocateUninitializedArray<byte>(requested);
        if (requested > 0 && !ctx.Memory.TryRead(bufferAddress, payload))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        return WriteDescriptor(ctx, fd, payload);
    }

    private static int WriteDescriptor(CpuContext ctx, int fd, byte[] payload)
    {
        var requested = payload.Length;
        if (fd == 1 || fd == 2)
        {
            GuestConsoleOutput.Write(Encoding.UTF8.GetString(payload), isError: fd == 2);
            ctx[CpuRegister.Rax] = unchecked((ulong)requested);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (KernelSocketCompatExports.TryWriteSocketFd(
                ctx,
                fd,
                payload,
                out var socketWriteError))
        {
            if (socketWriteError != OrbisGen2Result.ORBIS_GEN2_OK)
            {
                return (int)socketWriteError;
            }

            ctx[CpuRegister.Rax] = unchecked((ulong)requested);
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        Stream? stream;
        lock (_fdGate)
        {
            _openFiles.TryGetValue(fd, out stream);
        }

        if (stream is null)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!stream.CanWrite)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EBADF;
        }

        try
        {
            lock (stream)
            {
                if (IsAppendStream(stream))
                {
                    stream.Seek(0, SeekOrigin.End);
                }

                stream.Write(payload, 0, requested);
                stream.Flush();
            }
        }
        catch (IOException) when (stream is GuestPipeEndStream)
        {
            // No reader is left. FreeBSD also raises SIGPIPE; signals are not
            // delivered here (deviations.md), so only the errno is reported.
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EPIPE;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)requested);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "FN4gaPmuFV8",
        ExportName = "write",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixWrite(CpuContext ctx)
    {
        // On success KernelWriteUnderscore writes the byte count into RAX, which
        // the import bridge prefers over this return value.
        var result = KernelWriteUnderscore(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK
            ? 0
            : PosixFailure(ctx, result, notFoundErrno: Ebadf);
    }

    [SysAbiExport(
        Nid = "4wSze92BhLI",
        ExportName = "sceKernelWrite",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelWrite(CpuContext ctx) => KernelWriteUnderscore(ctx);

    [SysAbiExport(
        Nid = "lLMT9vJAck0",
        ExportName = "clock_gettime",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int ClockGettime(CpuContext ctx)
    {
        var clockId = unchecked((int)ctx[CpuRegister.Rdi]);
        var timespecAddress = ctx[CpuRegister.Rsi];
        var errno = KernelClocks.TryGetTime(clockId, out var seconds, out var nanoseconds);
        if (errno != 0)
        {
            return KernelErrno.Posix(ctx, errno);
        }

        if (timespecAddress == 0 ||
            !KernelClocks.TryWriteTimespec(ctx, timespecAddress, seconds, nanoseconds))
        {
            return KernelErrno.Posix(ctx, OrbisErrno.EFAULT);
        }

        ctx[CpuRegister.Rax] = 0;
        return 0;
    }

    [SysAbiExport(
        Nid = "smIj7eqzZE8",
        ExportName = "clock_getres",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int ClockGetres(CpuContext ctx)
    {
        var clockId = unchecked((int)ctx[CpuRegister.Rdi]);
        var timespecAddress = ctx[CpuRegister.Rsi];
        var errno = KernelClocks.TryGetResolution(clockId, out var seconds, out var nanoseconds);
        if (errno != 0)
        {
            return KernelErrno.Posix(ctx, errno);
        }

        // POSIX allows a null resolution pointer: the call then only validates
        // the clock id.
        if (timespecAddress != 0 &&
            !KernelClocks.TryWriteTimespec(ctx, timespecAddress, seconds, nanoseconds))
        {
            return KernelErrno.Posix(ctx, OrbisErrno.EFAULT);
        }

        ctx[CpuRegister.Rax] = 0;
        return 0;
    }

    [SysAbiExport(
        Nid = "vNe1w4diLCs",
        ExportName = "__tls_get_addr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int TlsGetAddr(CpuContext ctx)
    {
        var tlsInfoAddress = ctx[CpuRegister.Rdi];
        if (tlsInfoAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!ctx.TryReadUInt64(tlsInfoAddress, out var moduleId) ||
            !ctx.TryReadUInt64(tlsInfoAddress + sizeof(ulong), out var offset))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = ResolveTlsAddress(ctx, moduleId, offset);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static ulong ResolveTlsAddress(CpuContext ctx, ulong moduleId, ulong offset)
    {
        return SharpEmu.HLE.GuestTlsTemplate.ResolveAddress(ctx, moduleId, offset);
    }

    [SysAbiExport(
        Nid = "pB-yGZ2nQ9o",
        ExportName = "_sceKernelSetThreadAtexitCount",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelSetThreadAtexitCount(CpuContext ctx)
    {
        _threadAtexitCountCallback = ctx[CpuRegister.Rdi];
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "WhCc1w3EhSI",
        ExportName = "_sceKernelSetThreadAtexitReport",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelSetThreadAtexitReport(CpuContext ctx)
    {
        _threadAtexitReportCallback = ctx[CpuRegister.Rdi];
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "rNhWz+lvOMU",
        ExportName = "_sceKernelSetThreadDtors",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelSetThreadDtors(CpuContext ctx)
    {
        _threadDtorsCallback = ctx[CpuRegister.Rdi];
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>
    /// Invokes the registered runtime thread-destructor callback (set via
    /// <c>_sceKernelSetThreadDtors</c>) on the exiting guest thread. C++
    /// runtimes register this to flush per-thread cleanup that would
    /// otherwise leak.
    /// </summary>
    public static void RunThreadDtors(CpuContext ctx)
    {
        var callback = _threadDtorsCallback;
        if (callback == 0)
        {
            return;
        }

        _ = GuestThreadExecution.Scheduler?.TryCallGuestFunction(
            ctx,
            callback,
            0,
            0,
            0,
            0,
            "kernel_thread_dtors",
            out _);
    }

    [SysAbiExport(
        Nid = "Tz4RNUCBbGI",
        ExportName = "_sceKernelRtldThreadAtexitIncrement",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelRtldThreadAtexitIncrement(CpuContext ctx)
    {
        return KernelRtldThreadAtexitAdjust(ctx, delta: +1);
    }

    [SysAbiExport(
        Nid = "8OnWXlgQlvo",
        ExportName = "_sceKernelRtldThreadAtexitDecrement",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelRtldThreadAtexitDecrement(CpuContext ctx)
    {
        return KernelRtldThreadAtexitAdjust(ctx, delta: -1);
    }

    [SysAbiExport(
        Nid = "pO96TwzOm5E",
        ExportName = "sceKernelGetDirectMemorySize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetDirectMemorySize(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = DirectMemoryBudget;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "C0f7TJcbfac",
        ExportName = "sceKernelAvailableDirectMemorySize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAvailableDirectMemorySize(CpuContext ctx)
    {
        var arg0 = ctx[CpuRegister.Rdi];
        var arg1 = ctx[CpuRegister.Rsi];
        var arg2 = ctx[CpuRegister.Rdx];
        var arg3 = ctx[CpuRegister.Rcx];
        var arg4 = ctx[CpuRegister.R8];

        ulong totalAvailable;
        lock (_memoryGate)
        {
            totalAvailable = _directAllocations.AvailableBytes;
        }

        if (arg1 != 0 || arg2 != 0 || arg3 != 0 || arg4 != 0)
        {
            var searchStartRaw = unchecked((long)arg0);
            var searchEndRaw = unchecked((long)arg1);
            // Direct memory is handed out in 16 KiB pages, so spans are reported on that grain.
            var alignment = Math.Max(arg2, OrbisPageSize);
            var outAddress = arg3;
            var outSize = arg4;
            if (outAddress == 0 || outSize == 0)
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
            }

            if (!ctx.TryWriteUInt64(outAddress, 0) || !ctx.TryWriteUInt64(outSize, 0))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (searchStartRaw < 0 || searchEndRaw < 0)
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
            }

            var searchStart = (ulong)searchStartRaw;
            var searchEnd = Math.Min((ulong)searchEndRaw, DirectMemoryBudget);
            if (searchStart >= searchEnd)
            {
                return MemoryNoSpace;
            }

            bool foundSpan;
            ulong candidate;
            ulong rangeAvailable;
            lock (_memoryGate)
            {
                foundSpan = TryFindAvailableDirectMemorySpanLocked(
                    searchStart,
                    searchEnd,
                    alignment,
                    out candidate,
                    out rangeAvailable);
            }

            if (!foundSpan)
            {
                return MemoryNoSpace;
            }

            if (!ctx.TryWriteUInt64(outAddress, candidate) || !ctx.TryWriteUInt64(outSize, rangeAvailable))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var outSizeAddress = arg0;
        if (outSizeAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!ctx.TryWriteUInt64(outSizeAddress, totalAvailable))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "aNz11fnnzi4",
        ExportName = "sceKernelAvailableFlexibleMemorySize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAvailableFlexibleMemorySize(CpuContext ctx)
    {
        var outSizeAddress = ctx[CpuRegister.Rdi];
        if (outSizeAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        ulong available;
        lock (_memoryGate)
        {
            available = _flexibleBacking.Available;
        }

        if (!ctx.TryWriteUInt64(outSizeAddress, available))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "n1-v6FgU7MQ",
        ExportName = "sceKernelConfiguredFlexibleMemorySize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelConfiguredFlexibleMemorySize(CpuContext ctx)
    {
        var outSizeAddress = ctx[CpuRegister.Rdi];
        if (outSizeAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        Span<byte> sizeBytes = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(sizeBytes, FlexibleMemoryBudget);
        return ctx.Memory.TryWrite(outSizeAddress, sizeBytes)
            ? (int)OrbisGen2Result.ORBIS_GEN2_OK
            : (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
    }

    [SysAbiExport(
        Nid = "rTXw65xmLIA",
        ExportName = "sceKernelAllocateDirectMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAllocateDirectMemory(CpuContext ctx) =>
        AllocateDirectMemoryCore(
            ctx,
            "allocate_direct",
            unchecked((long)ctx[CpuRegister.Rdi]),
            unchecked((long)ctx[CpuRegister.Rsi]),
            ctx[CpuRegister.Rdx],
            ctx[CpuRegister.Rcx],
            unchecked((int)ctx[CpuRegister.R8]),
            ctx[CpuRegister.R9]);

    [SysAbiExport(
        Nid = "B+vc2AO2Zrc",
        ExportName = "sceKernelAllocateMainDirectMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAllocateMainDirectMemory(CpuContext ctx)
    {
        ulong limit;
        lock (_memoryGate)
            limit = _directMemoryBudget;
        return AllocateDirectMemoryCore(
            ctx,
            "allocate_main_direct",
            0,
            (long)limit,
            ctx[CpuRegister.Rdi],
            ctx[CpuRegister.Rsi],
            unchecked((int)ctx[CpuRegister.Rdx]),
            ctx[CpuRegister.Rcx]);
    }

    // Arguments are checked before anything is allocated, and the result slot is probed first,
    // so every failure leaves the physical map unchanged.
    private static int AllocateDirectMemoryCore(CpuContext ctx, string operation, long searchStart, long searchEnd,
        ulong length, ulong alignment, int memoryType, ulong outAddress)
    {
        int Fail(int result, ulong selected = 0)
        {
            TraceDirectMemoryCall(ctx, operation, length, alignment, memoryType, outAddress, selected,
                (OrbisGen2Result)result);
            var main = operation == "allocate_main_direct";
            return NoteMemoryCall(ctx, main ? "sceKernelAllocateMainDirectMemory" : "sceKernelAllocateDirectMemory",
                main ? 4 : 6, result, address: 0);
        }

        if (outAddress == 0 || searchStart < 0 || searchEnd <= searchStart || length == 0 ||
            !IsAligned(length, OrbisPageSize) || (alignment != 0 && !IsAligned(alignment, OrbisPageSize)) ||
            (alignment & (alignment - 1)) != 0 || !IsValidMemoryType(memoryType))
            return Fail(MemoryInvalidArgument);
        if (!ctx.TryWriteUInt64(outAddress, 0))
            return Fail(MemoryFault);

        var align = Math.Max(alignment, OrbisPageSize);
        ulong selectedAddress;
        lock (_memoryGate)
        {
            _ = ResolveBackingSpace(ctx);
            if (!TryAllocateDirectMemoryLocked((ulong)searchStart, (ulong)searchEnd, length, align, memoryType,
                    _directMemoryBudget, out selectedAddress))
                return Fail(MemoryTryAgain);
            if (!ctx.TryWriteUInt64(outAddress, selectedAddress))
            {
                _directAllocations.ReleaseRange(selectedAddress, length);
                return Fail(MemoryFault, selectedAddress);
            }
        }

        TraceDirectMemoryCall(ctx, operation, length, align, memoryType, outAddress, selectedAddress,
            OrbisGen2Result.ORBIS_GEN2_OK);
        return 0;
    }

    [SysAbiExport(
        Nid = "MBuItvba6z8",
        ExportName = "sceKernelReleaseDirectMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelReleaseDirectMemory(CpuContext ctx)
        => RunDirectReleaseTransaction(ctx, () => ReleaseDirectMemoryCore(ctx));

    // A release whose pages no mapping inside GPU memory shows changes nothing the GPU worker reads.
    private static int RunDirectReleaseTransaction(CpuContext ctx, Func<int> release)
    {
        var start = ctx[CpuRegister.Rdi];
        var length = ctx[CpuRegister.Rsi];
        return TryRunNewMappings(() => IsReleaseOutsideGpuMemory(start, length), release, out var direct)
            ? direct
            : RunMappingTransaction(release);
    }

    private static bool IsReleaseOutsideGpuMemory(ulong start, ulong length)
    {
        if (length == 0 || start > ulong.MaxValue - length)
            return false;
        foreach (var region in _mappedRegions.FindDirectOverlaps(start, length))
        {
            if (!IsUnmapOutsideGpuMemory(region.Address, region.Length))
                return false;
        }

        return true;
    }

    private static int ReleaseDirectMemoryCore(CpuContext ctx)
    {
        var start = ctx[CpuRegister.Rdi];
        var length = ctx[CpuRegister.Rsi];
        if (ShouldTraceDirectMemory())
            Console.Error.WriteLine($"[LOADER][TRACE] release_direct offset=0x{start:X} size=0x{length:X}");
        if ((long)start < 0 || !IsAligned(start, OrbisPageSize) || !IsAligned(length, OrbisPageSize))
            return MemoryInvalidArgument;
        lock (_memoryGate)
        {
            if (length != 0)
                _ = TryReleaseDirectMemoryRangeLocked(ctx, start, length);
        }
        return 0;
    }

    [SysAbiExport(
    Nid = "hwVSPCmp5tM",
    ExportName = "sceKernelCheckedReleaseDirectMemory",
    Target = Generation.Gen4 | Generation.Gen5,
    LibraryName = "libKernel")]
    public static int KernelCheckedReleaseDirectMemory(CpuContext ctx)
        => RunDirectReleaseTransaction(ctx, () => CheckedReleaseDirectMemoryCore(ctx));

    private static int CheckedReleaseDirectMemoryCore(CpuContext ctx)
    {
        var start = ctx[CpuRegister.Rdi];
        var length = ctx[CpuRegister.Rsi];
        if (ShouldTraceDirectMemory())
            Console.Error.WriteLine($"[LOADER][TRACE] release_direct_checked offset=0x{start:X} size=0x{length:X}");
        if ((long)start < 0 || !IsAligned(start, OrbisPageSize) || !IsAligned(length, OrbisPageSize))
            return MemoryInvalidArgument;
        lock (_memoryGate)
        {
            return length == 0 || TryReleaseDirectMemoryRangeLocked(ctx, start, length)
                ? 0 : unchecked((int)0x80020002);
        }
    }

    [SysAbiExport(
        Nid = "L-Q3LEjIbgA",
        ExportName = "sceKernelMapDirectMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMapDirectMemory(CpuContext ctx)
    {
        return MapDirectMemoryCore(
            ctx,
            inOutAddressPointer: ctx[CpuRegister.Rdi],
            length: ctx[CpuRegister.Rsi],
            protection: unchecked((int)ctx[CpuRegister.Rdx]),
            flags: ctx[CpuRegister.Rcx],
            directMemoryStart: ctx[CpuRegister.R8],
            alignment: ctx[CpuRegister.R9]);
    }

    [SysAbiExport(
        Nid = "BQQniolj9tQ",
        ExportName = "sceKernelMapDirectMemory2",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMapDirectMemory2(CpuContext ctx)
    {
        // The "2" variant inserts a memoryType argument (rdx) ahead of v1's
        // protection, shifting protection/flags/directMemoryStart down one
        // register each and pushing alignment onto the stack (the 7th argument,
        // at [rsp + 8], above the return address). The type applies to this
        // mapping only.
        if (!ctx.TryReadUInt64(ctx[CpuRegister.Rsp] + sizeof(ulong), out var alignment))
            return MemoryFault;
        var memoryType = unchecked((int)ctx[CpuRegister.Rdx]);
        if (!IsValidMemoryType(memoryType))
            return MemoryInvalidArgument;

        return MapDirectMemoryCore(
            ctx,
            inOutAddressPointer: ctx[CpuRegister.Rdi],
            length: ctx[CpuRegister.Rsi],
            protection: unchecked((int)ctx[CpuRegister.Rcx]),
            flags: ctx[CpuRegister.R8],
            directMemoryStart: ctx[CpuRegister.R9],
            alignment: alignment,
            memoryType: memoryType);
    }

    private static int MapDirectMemoryCore(CpuContext ctx, ulong inOutAddressPointer, ulong length,
        int protection, ulong flags, ulong directMemoryStart, ulong alignment, int? memoryType = null, string? name = null)
        => NoteMemoryCallAt(ctx, memoryType is null ? "sceKernelMapDirectMemory" : "sceKernelMapDirectMemory2", 6, RunMappingTransaction(
            () => MapDirectMemoryTransaction(ctx, inOutAddressPointer, length, protection, flags, directMemoryStart,
                alignment, memoryType, name),
            () => IsNewMappingOutsideGpuMemory(ctx, inOutAddressPointer, length, flags)), inOutAddressPointer);

    // A kernel-placed mapping lands in free space; a fixed one must target untouched space.
    private static bool IsNewMappingOutsideGpuMemory(CpuContext ctx, ulong inOutAddressPointer, ulong length, ulong flags) =>
        (flags & OrbisKernelMapFixed) == 0 ||
        (ctx.TryReadUInt64(inOutAddressPointer, out var requested) &&
            IsUntouchedByGpu(GuestVaHole.TranslateRange(requested, length), length));

    private static MappingTraits TraitsFromMapFlags(ulong flags) =>
        (flags & OrbisKernelMapNoCoalesce) != 0 ? MappingTraits.NoCoalesce : MappingTraits.None;

    private static int MapDirectMemoryTransaction(CpuContext ctx, ulong inOutAddressPointer, ulong length,
        int protection, ulong flags, ulong directMemoryStart, ulong alignment, int? memoryType, string? name)
    {
        using var mapProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelDirectMap);
        if (inOutAddressPointer == 0)
            return MemoryFault;
        if (!IsValidMapRange(length, alignment) || (long)directMemoryStart < 0 ||
            !IsAligned(directMemoryStart, OrbisPageSize) ||
            !TryResolveMapAlignment(flags, MapDirectAllowedFlags, alignment, out alignment))
            return MemoryInvalidArgument;
        if ((protection & OrbisProtCpuExec) != 0)
            return MemoryAccessDenied;
        if (!TryDecodeMappedProtection(protection, out var mode))
            return MemoryInvalidArgument;
        if (!ctx.TryReadUInt64(inOutAddressPointer, out var requested))
            return MemoryFault;
        if ((flags & OrbisKernelMapFixed) != 0)
            requested = RelocateFixedRequest(requested, length);
        if ((flags & OrbisKernelMapFixed) != 0 &&
            (requested == 0 || !IsAligned(requested, OrbisPageSize) || requested > ulong.MaxValue - length))
            return MemoryInvalidArgument;
        // The result is written before the mapping is published, so a fault leaves no mapping behind.
        if (!ctx.TryWriteUInt64(inOutAddressPointer, requested))
            return MemoryFault;

        lock (_memoryGate)
        {
            bool physicalSpanValid;
            using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelMapPhysicalValidation))
                physicalSpanValid = HasPhysicalSpan(directMemoryStart, length);
            if (!physicalSpanValid)
            {
                ReportMapFailure("physical-span", requested, length, directMemoryStart, flags);
                return MemoryNoSpace;
            }
            var space = ResolveBackingSpace(ctx);
            if (space is null || !TrySelectReplacingBackingAddress(space, requested, length, alignment, flags, out var address, out var replaced,
                    searchBase: GuestPlacementBase(ctx)))
            {
                ReportMapFailure(space is null ? "no-backing" : "address-selection", requested, length, directMemoryStart, flags);
                return MemoryNoSpace;
            }
            if (!space.TryMapBacked(address, length, directMemoryStart, mode, out var failure))
            {
                ReportMapFailure($"host-view:{failure}", address, length, directMemoryStart, flags);
                RestoreReplacedLocked(space, address, length, replaced);
                return MemoryNoSpace;
            }
            if (!ctx.TryWriteUInt64(inOutAddressPointer, address))
            {
                _ = space.TryUnmapBacked(address, length);
                RestoreReplacedLocked(space, address, length, replaced);
                return MemoryFault;
            }
            CommitReplacedLocked(replaced);
            var type = memoryType ?? AllocatedMemoryTypeLocked(directMemoryStart);
            RecordDirectMappingLocked(new MappedRegion(address, length, protection,
                false, true, directMemoryStart, directMemoryStart, MemoryType: type, Name: name,
                Traits: TraitsFromMapFlags(flags)), mode);
            if (ShouldTraceDirectMemory())
                Console.Error.WriteLine($"[LOADER][TRACE] map_direct applied address=0x{address:X} requested=0x{requested:X} size=0x{length:X} offset=0x{directMemoryStart:X} flags=0x{flags:X}");
            return 0;
        }
    }

    // FIXED, NO_OVERWRITE, DMEM_COMPAT, NO_COALESCE, ALIGNED_x and the ignored heap bit 0x8000;
    // the direct calls also tolerate the POSIX SHARED/PRIVATE bits.
    private const ulong MapFlexibleAllowedFlags = 0xFF408490UL;
    private const ulong MapDirectAllowedFlags = MapFlexibleAllowedFlags | 0x3UL;

    // The effective alignment is the larger of the argument, ALIGNED_x and the 16 KiB page.
    private static bool TryResolveMapAlignment(ulong flags, ulong allowedFlags, ulong alignment, out ulong effective)
    {
        effective = 0;
        var shift = (flags >> 24) & 0xFF;
        if ((flags & ~allowedFlags) != 0 || (shift != 0 && (shift < 14 || shift > 31)))
            return false;
        effective = Math.Max(OrbisPageSize, Math.Max(alignment, shift == 0 ? 0 : 1UL << (int)shift));
        return true;
    }

    [SysAbiExport(
        Nid = "NcaWUxfMNIQ",
        ExportName = "sceKernelMapNamedDirectMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMapNamedDirectMemory(CpuContext ctx)
    {
        // The name is the 7th argument, the first stack slot above the return address.
        string? name = null;
        if (!ctx.TryGetImportStackArgument(0, out var nameAddress) &&
            !ctx.TryReadUInt64(ctx[CpuRegister.Rsp] + sizeof(ulong), out nameAddress))
            return MemoryFault;
        if (nameAddress != 0)
        {
            var nameResult = TryReadRangeName(ctx, nameAddress, out name);
            if (nameResult != 0)
                return nameResult;
        }

        return MapDirectMemoryCore(
            ctx,
            inOutAddressPointer: ctx[CpuRegister.Rdi],
            length: ctx[CpuRegister.Rsi],
            protection: unchecked((int)ctx[CpuRegister.Rdx]),
            flags: ctx[CpuRegister.Rcx],
            directMemoryStart: ctx[CpuRegister.R8],
            alignment: ctx[CpuRegister.R9],
            name: name);
    }

    [SysAbiExport(
        Nid = "mL8NDH86iQI",
        ExportName = "sceKernelMapNamedFlexibleMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMapNamedFlexibleMemory(CpuContext ctx)
    {
        string? name = null;
        var nameAddress = ctx[CpuRegister.R8];
        if (nameAddress != 0)
        {
            var nameResult = TryReadRangeName(ctx, nameAddress, out name);
            if (nameResult != 0)
                return nameResult;
        }
        return MapFlexibleMemory(ctx, name);
    }

    private static int MapFlexibleMemory(CpuContext ctx, string? name)
        => NoteMemoryCallAt(ctx, "sceKernelMapFlexibleMemory", 4,
            RunMappingTransaction(() => MapFlexibleMemoryCore(ctx, name)), ctx[CpuRegister.Rdi]);

    private static int MapFlexibleMemoryCore(CpuContext ctx, string? name)
    {
        var pointer = ctx[CpuRegister.Rdi];
        var length = ctx[CpuRegister.Rsi];
        var protection = unchecked((int)ctx[CpuRegister.Rdx]);
        var flags = ctx[CpuRegister.Rcx];
        if (pointer == 0 || !IsValidMapRange(length, 0) ||
            !TryResolveMapAlignment(flags, MapFlexibleAllowedFlags, 0, out var alignment) ||
            !TryDecodeMappedProtection(protection, out var mode))
            return MemoryInvalidArgument;
        if (!ctx.TryReadUInt64(pointer, out var requested))
            return MemoryFault;
        if ((flags & OrbisKernelMapFixed) != 0)
            requested = RelocateFixedRequest(requested, length);
        if ((flags & OrbisKernelMapFixed) != 0 &&
            (requested == 0 || !IsAligned(requested, alignment) || requested > ulong.MaxValue - length))
            return MemoryInvalidArgument;
        if (!ctx.TryWriteUInt64(pointer, requested))
            return MemoryFault;
        lock (_memoryGate)
            return MapFlexibleLocked(ctx, pointer, requested, length, protection, mode, flags, alignment, name, out _);
    }

    // Maps flexible memory and writes the address to *pointer before publishing the mapping.
    private static int MapFlexibleLocked(CpuContext ctx, ulong pointer, ulong requested, ulong length, int protection,
        GuestPageProtection mode, ulong flags, ulong alignment, string? name, out ulong mappedAddress,
        MappingTraits extraTraits = MappingTraits.None)
    {
        mappedAddress = 0;
        // A fixed request may reuse the flexible memory it replaces.
        var replacedFlexible = (flags & OrbisKernelMapFixed) == 0 ? 0UL
            : GetMappingSlices(requested, length).Where(region => region.IsFlexible).Aggregate(0UL, (sum, region) => sum + region.Length);
        if (length > _flexibleBacking.Available + replacedFlexible)
            return MemoryNoSpace;
        var space = ResolveBackingSpace(ctx);
        if (space is null || !TrySelectReplacingBackingAddress(space, requested, length, alignment, flags, out var address, out var replaced,
                searchBase: GuestPlacementBase(ctx), windowHint: (mode & GuestPageProtection.Execute) == 0)) // code in the window runs, but each way in faults
            return MemoryNoSpace;
        // The replaced bytes stay owned (and untouched) while the new mapping is made, so a
        // failure can restore them intact; only a pool too full for both gives them up first.
        var ownershipReleased = length > _flexibleBacking.Available;
        if (ownershipReleased)
            CommitReplacedLocked(replaced, releaseToHost: false);
        if (!_flexibleBacking.TryMap(space, address, length, mode, out var blocks))
        {
            RestoreReplacedLocked(space, address, length, replaced, ownershipReleased);
            return MemoryNoSpace;
        }
        if (pointer != 0 && !ctx.TryWriteUInt64(pointer, address))
        {
            foreach (var block in blocks)
                _ = space.TryUnmapBacked(block.Address, block.Size);
            _flexibleBacking.Release(address, length);
            RestoreReplacedLocked(space, address, length, replaced, ownershipReleased);
            return MemoryFault;
        }
        if (!ownershipReleased)
            CommitReplacedLocked(replaced);
        else
            ReleaseReplacedFlexibleLocked(replaced);
        foreach (var block in blocks)
            ReplaceMappedRegionRangeLocked(new MappedRegion(block.Address, block.Size, protection,
                true, false, 0, block.Offset, Name: name, Traits: TraitsFromMapFlags(flags) | extraTraits));
        GuestGpuMemoryHook.NoteMapped(address, length, mode);
        mappedAddress = address;
        // Flexible memory the GPU may write gets its owners when mapped, as direct memory does.
        if ((protection & OrbisProtGpuWrite) != 0)
            GuestGpuMemoryHook.Current?.EnsureGpuCoverage(address, length);
        return 0;
    }

    [SysAbiExport(
        Nid = "IWIBBdTHit4",
        ExportName = "sceKernelMapFlexibleMemory",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMapFlexibleMemory(CpuContext ctx) => MapFlexibleMemory(ctx, name: null);

    [SysAbiExport(
        Nid = "4h6F1LLbTiw",
        ExportName = "sceKernelMapNamedFlexibleMemoryInternal",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMapFlexibleMemoryInternal(CpuContext ctx)
    {
        return KernelMapNamedFlexibleMemory(ctx);
    }

    [SysAbiExport(
        Nid = "2SKEx6bSq-4",
        ExportName = "sceKernelBatchMap",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelBatchMap(CpuContext ctx)
    {
        return KernelBatchMapCore(ctx, OrbisKernelMapFixed);
    }

    [SysAbiExport(
        Nid = "kBJzF8x4SyE",
        ExportName = "sceKernelBatchMap2",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelBatchMap2(CpuContext ctx)
    {
        return KernelBatchMapCore(ctx, unchecked((int)ctx[CpuRegister.Rcx]));
    }

    [SysAbiExport(
        Nid = "cQke9UuBQOk",
        ExportName = "sceKernelMunmap",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMunmap(CpuContext ctx) =>
        NoteMemoryCall(ctx, "sceKernelMunmap", 2, KernelMunmapCore(ctx), ctx[CpuRegister.Rdi]);

    private static int KernelMunmapCore(CpuContext ctx)
    {
        if (!TryGetUnmapRange(ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], out var address, out var length))
            return MemoryInvalidArgument;
        // A range that no GPU-registered span or lazy aperture reaches holds nothing the GPU worker must drop first.
        return TryRunNewMappings(() => IsUnmapOutsideGpuMemory(address, length), () => UnmapMemoryCore(ctx, address, length), out var direct)
            ? direct
            : RunMappingTransaction(() => UnmapMemoryCore(ctx, address, length), onlyUncachedUnmaps: memory => memory.IsRangeUncached(address, length));
    }

    // munmap takes any address and length and works on the whole pages they touch: a caller of mmap passes the length
    // it asked for, not the rounded one it got. The first page is below the lowest user address, which is an error.
    // A range inside the host's blocked hole is where its mapping was moved to.
    private static bool TryGetUnmapRange(ulong requested, ulong requestedLength, out ulong address, out ulong length)
    {
        address = 0;
        return TryNormalizeProtectRange(requested, requestedLength, out var start, out length) && start != 0 &&
            (address = GuestVaHole.TranslateRange(start, length)) <= ulong.MaxValue - length;
    }

    private static bool IsUnmapOutsideGpuMemory(ulong address, ulong length) =>
        length != 0 && address <= ulong.MaxValue - length && !GuestGpuMemoryHook.OverlapsRegistered(address, length) &&
        !GuestGpuMemoryHook.OverlapsLazyRange(address, length);

    private static int UnmapMemoryCore(CpuContext ctx, ulong address, ulong length)
    {
        using var unmapProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelMemoryUnmap);
        lock (_memoryGate)
        {
            MappedRegion[] regions;
            using (GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelUnmapRangeLookup))
                regions = GetMappingSlices(address, length);
            // FreeBSD's munmap returns 0 for pages nothing maps. Releasing direct memory drops its mappings, so an unmap
            // after it finds none.
            if (regions.Length == 0)
                return 0;
            var space = ResolveBackingSpace(ctx);
            if (space is null && regions.Any(region => region.IsBacked || region.IsReserved))
                return MemoryAccessDenied;
            for (var index = 0; index < regions.Length;)
            {
                // Backed mappings that follow each other are unmapped together, so a host view that holds several of
                // them is unmapped once (TryUnmapViews).
                var first = index;
                if (IsBackedOrReserved(regions[index]))
                {
                    while (++index < regions.Length && IsBackedOrReserved(regions[index])) { }
                    if (!TryUnmapViews(space!, regions[first..index]))
                        return MemoryAccessDenied;
                }
                else if (_directMappingTransaction)
                {
                    UnregisterFreeRange(regions[index].Address, regions[index].Length);
                    index++;
                }
                else
                {
                    GuestGpuMemoryHook.NoteUnmapped(regions[index].Address, regions[index].Length);
                    index++;
                }
                for (var part = first; part < index; part++)
                {
                    ReleaseBackingOwnershipLocked(regions[part]);
                    RemoveMappingLocked(regions[part].Address, regions[part].Length);
                }
            }
            if (regions.Any(region => region.IsJit))
                ReleaseUnreferencedJitObjectsLocked();
            return 0;

            static bool IsBackedOrReserved(MappedRegion region) => region.IsBacked || region.IsReserved;
        }
    }

    [SysAbiExport(
        Nid = "BHouLQzh0X0",
        ExportName = "sceKernelDirectMemoryQuery",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDirectMemoryQuery(CpuContext ctx)
    {
        var offset = ctx[CpuRegister.Rdi];
        var flags = ctx[CpuRegister.Rsi];
        var infoAddress = ctx[CpuRegister.Rdx];
        var infoSize = ctx[CpuRegister.Rcx];
        if (infoAddress == 0 || infoSize < 24)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (offset >= DirectMemoryBudget)
        {
            // Real hardware returns EACCES here (0x8002000D), not ENOENT.
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_DELETED;
        }

        var findNext = (flags & 1) != 0;
        var found = false;
        var matchStart = 0UL;
        var matchEnd = 0UL;
        var matchMemoryType = 0;

        lock (_memoryGate)
        {
            if (_directAllocations.TryFindAllocation(offset, findNext, out var block))
            {
                found = true;
                matchStart = block.Start;
                matchEnd = block.Start + block.Length;
                matchMemoryType = block.MemoryType;
            }
        }

        if (!found)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_DELETED;
        }

        if (ShouldTraceDirectMemory())
            Console.Error.WriteLine($"[LOADER][TRACE] query_direct offset=0x{offset:X} flags=0x{flags:X} start=0x{matchStart:X} end=0x{matchEnd:X}");
        if (!ctx.TryWriteUInt64(infoAddress, matchStart) ||
            !ctx.TryWriteUInt64(infoAddress + sizeof(ulong), matchEnd) ||
            !TryWriteInt32(ctx, infoAddress + (sizeof(ulong) * 2), matchMemoryType))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>
    /// POSIX form of <see cref="KernelMprotect"/>: the same (addr, len, prot)
    /// arguments, but -1 and errno on failure. Imported by libcohtml, whose embedded V8 changes page
    /// permissions through this name when moving JIT pages between writable and
    /// executable.
    /// </summary>
    [SysAbiExport(
        Nid = "YQOfxL4QfeU",
        ExportName = "mprotect",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixMprotect(CpuContext ctx)
    {
        var result = KernelMprotect(ctx);
        return result == 0 ? 0 : PosixFailure(ctx, result);
    }

    /// <summary>
    /// POSIX form of <see cref="KernelMunmap"/>: the same (addr, len) arguments,
    /// but -1 and errno on failure.
    /// </summary>
    [SysAbiExport(
        Nid = "UqDGjXA5yUM",
        ExportName = "munmap",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixMunmap(CpuContext ctx)
    {
        var result = KernelMunmap(ctx);
        return result == 0 ? 0 : PosixFailure(ctx, result);
    }

    /// <summary>
    /// Reports the 16 KiB page granularity this backend maps and aligns against
    /// (<see cref="OrbisPageSize"/>), not the host's 4 KiB. An allocator that
    /// rounded to the host value would hand back sub-page offsets that every
    /// mapping call here then rejects for misalignment.
    /// </summary>
    [SysAbiExport(
        Nid = "k+AXqu2-eBc",
        ExportName = "getpagesize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixGetPageSize(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = OrbisPageSize;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "vSMAm3cxYTY",
        ExportName = "sceKernelMprotect",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMprotect(CpuContext ctx) =>
        NoteMemoryCall(ctx, "sceKernelMprotect", 3,
            ProtectMappedRange(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi], unchecked((int)ctx[CpuRegister.Rdx])),
            ctx[CpuRegister.Rdi]);

    [SysAbiExport(
        Nid = "9bfdLIyuwCY",
        ExportName = "sceKernelMtypeprotect",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelMtypeprotect(CpuContext ctx) =>
        NoteMemoryCall(ctx, "sceKernelMtypeprotect", 4,
            IsValidMemoryType(unchecked((int)ctx[CpuRegister.Rdx]))
                ? ProtectMappedRange(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi],
                    unchecked((int)ctx[CpuRegister.Rcx]), unchecked((int)ctx[CpuRegister.Rdx]))
                : MemoryInvalidArgument,
            ctx[CpuRegister.Rdi]);

    private static int KernelRtldThreadAtexitAdjust(CpuContext ctx, int delta)
    {
        var counterAddress = ctx[CpuRegister.Rdi];
        if (counterAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!ctx.TryReadUInt64(counterAddress, out var value))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var adjusted = delta >= 0
            ? unchecked(value + (ulong)delta)
            : value >= (ulong)(-delta)
                ? unchecked(value - (ulong)(-delta))
                : 0UL;
        if (!ctx.TryWriteUInt64(counterAddress, adjusted))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = adjusted;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int SnprintfCore(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var bufferSize = ctx[CpuRegister.Rsi];
        var formatAddress = ctx[CpuRegister.Rdx];

        if (TryFastSnprintf(
                ctx,
                destination,
                bufferSize,
                formatAddress,
                new RegisterPrintfArgumentSource(ctx, 3),
                out var fastResult))
        {
            return fastResult;
        }

        if (!TryReadCString(ctx, formatAddress, 1_048_576, out var formatBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        return WriteSnprintfOutput(ctx, destination, bufferSize, FormatBytesFromVarArgs(ctx, formatBytes, firstGpArgIndex: 3));
    }

    private static int VsnprintfCore(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var bufferSize = ctx[CpuRegister.Rsi];
        var formatAddress = ctx[CpuRegister.Rdx];
        var vaListAddress = ctx[CpuRegister.Rcx];

        if (TryCreateVaListCursor(ctx, vaListAddress, out var fastCursor)
            && TryFastSnprintf(ctx, destination, bufferSize, formatAddress, fastCursor, out var fastResult))
        {
            return fastResult;
        }

        if (!TryReadCString(ctx, formatAddress, 1_048_576, out var formatBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        TryFormatBytesFromVaList(ctx, formatBytes, vaListAddress, out var rendered);
        return WriteSnprintfOutput(ctx, destination, bufferSize, rendered);
    }

    private static int SwprintfCore(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var bufferSize = ctx[CpuRegister.Rsi];
        var formatAddress = ctx[CpuRegister.Rdx];

        if (!TryReadWideCString(ctx, formatAddress, 1_048_576, out var formatUnits))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var format = DecodeWideUnits(formatUnits);
        var argumentSource = new RegisterPrintfArgumentSource(ctx, 3);
        var rendered = FormatString(ctx, format, ref argumentSource, wideOutput: true);
        TraceWidePrintf(ctx, "swprintf", destination, bufferSize, format, rendered);
        return WriteSwprintfOutput(ctx, destination, bufferSize, rendered);
    }

    private static int VswprintfCore(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var bufferSize = ctx[CpuRegister.Rsi];
        var formatAddress = ctx[CpuRegister.Rdx];
        var vaListAddress = ctx[CpuRegister.Rcx];

        if (!TryReadWideCString(ctx, formatAddress, 1_048_576, out var formatUnits))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var format = DecodeWideUnits(formatUnits);
        string rendered;
        if (!TryCreateVaListCursor(ctx, vaListAddress, out var vaCursor))
        {
            rendered = format;
        }
        else
        {
            TraceWidePrintfVaList(ctx, "vswprintf", format, vaListAddress, vaCursor);
            rendered = FormatString(ctx, format, ref vaCursor, wideOutput: true);
        }

        TraceWidePrintf(ctx, "vswprintf", destination, bufferSize, format, rendered);
        return WriteSwprintfOutput(ctx, destination, bufferSize, rendered);
    }

    private static bool TryCreateVaListCursor(CpuContext ctx, ulong vaListAddress, out SysVAmd64VaListCursor cursor)
    {
        cursor = default;
        if (vaListAddress == 0)
        {
            return false;
        }

        Span<byte> vaList = stackalloc byte[24];
        if (!TryReadCompat(ctx, vaListAddress, vaList))
        {
            return false;
        }

        cursor = new SysVAmd64VaListCursor(
            ctx,
            vaListAddress,
            BinaryPrimitives.ReadUInt32LittleEndian(vaList),
            BinaryPrimitives.ReadUInt32LittleEndian(vaList[4..]),
            BinaryPrimitives.ReadUInt64LittleEndian(vaList[8..]),
            BinaryPrimitives.ReadUInt64LittleEndian(vaList[16..]));
        return true;
    }

    internal static bool TryFormatBytesFromVaList(
        CpuContext ctx,
        byte[] format,
        ulong vaListAddress,
        out byte[] rendered)
    {
        if (!TryCreateVaListCursor(ctx, vaListAddress, out var vaCursor))
        {
            rendered = format;
            return false;
        }

        rendered = FormatBytes(ctx, format, ref vaCursor);
        return true;
    }

    private static int WriteSnprintfOutput(
        CpuContext ctx,
        ulong destination,
        ulong bufferSize,
        ReadOnlySpan<byte> outputBytes)
    {
        if (bufferSize != 0 && destination != 0)
        {
            var maxWritable = (int)Math.Min((ulong)int.MaxValue, bufferSize - 1);
            var copyLength = Math.Min(maxWritable, outputBytes.Length);
            if (copyLength > 0 && !ctx.Memory.TryWrite(destination, outputBytes[..copyLength]))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            Span<byte> nullTerminator = stackalloc byte[1];
            if (!ctx.Memory.TryWrite(destination + (ulong)copyLength, nullTerminator))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)outputBytes.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int WriteSwprintfOutput(
        CpuContext ctx,
        ulong destination,
        ulong bufferSize,
        string rendered)
    {
        if (bufferSize != 0 && destination != 0)
        {
            var maxWritableChars = (int)Math.Min((ulong)int.MaxValue, bufferSize - 1);
            var copyLength = Math.Min(maxWritableChars, rendered.Length);
            if (copyLength > 0)
            {
                var outputBytes = Encoding.Unicode.GetBytes(rendered[..copyLength]);
                if (!TryWriteCompat(ctx, destination, outputBytes))
                {
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }
            }

            Span<byte> nullTerminator = stackalloc byte[WideCharSize];
            if (!TryWriteCompat(ctx, destination + ((ulong)copyLength * WideCharSize), nullTerminator))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        // Unlike snprintf, swprintf and vswprintf answer -1 when the output does not fit in
        // bufferSize wide characters, terminator included. Callers rely on it: UE's string
        // formatting grows its stack buffer on -1, and a length instead tells it the
        // truncated text was complete.
        ctx[CpuRegister.Rax] = (ulong)rendered.Length >= bufferSize
            ? ulong.MaxValue
            : unchecked((ulong)rendered.Length);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static void TraceWidePrintf(CpuContext ctx, string exportName, ulong destination, ulong bufferSize, string format, string rendered)
    {
        if (!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_WIDE_PRINTF"), "1", StringComparison.Ordinal))
        {
            return;
        }

        var formatPreview = format.Length > 160 ? format[..160] + "..." : format;
        var renderedPreview = rendered.Length > 160 ? rendered[..160] + "..." : rendered;
        Console.Error.WriteLine(
            $"[LOADER][TRACE] {exportName}: dst=0x{destination:X16} count=0x{bufferSize:X} len={rendered.Length} fmt='{formatPreview}' rendered='{renderedPreview}'");
    }

    private static void TraceWidePrintfVaList(
        CpuContext ctx,
        string exportName,
        string format,
        ulong vaListAddress,
        SysVAmd64VaListCursor cursor)
    {
        if (!ShouldTraceWidePrintfArgs(format))
        {
            return;
        }

        Console.Error.WriteLine(
            $"[LOADER][TRACE] {exportName}: va_list=0x{vaListAddress:X16} gp_offset={cursor.GpOffset} fp_offset={cursor.FpOffset} overflow=0x{cursor.OverflowArgArea:X16} reg_save=0x{cursor.RegSaveArea:X16}");

        if (cursor.RegSaveArea != 0)
        {
            for (var i = 0; i < 6; i++)
            {
                var slotAddress = cursor.RegSaveArea + ((ulong)i * 8);
                var valueText = TryReadUInt64Compat(ctx, slotAddress, out var value)
                    ? $"0x{value:X16}"
                    : "<unreadable>";
                Console.Error.WriteLine(
                    $"[LOADER][TRACE] {exportName}: reg_save.gp[{i}] @0x{slotAddress:X16} = {valueText}");
            }
        }

        if (cursor.OverflowArgArea != 0)
        {
            for (var i = 0; i < 4; i++)
            {
                var slotAddress = cursor.OverflowArgArea + ((ulong)i * 8);
                var valueText = TryReadUInt64Compat(ctx, slotAddress, out var value)
                    ? $"0x{value:X16}"
                    : "<unreadable>";
                Console.Error.WriteLine(
                    $"[LOADER][TRACE] {exportName}: overflow[{i}] @0x{slotAddress:X16} = {valueText}");
            }
        }
    }

    private static bool ShouldTraceWidePrintfArgs(string format)
    {
        if (!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_WIDE_PRINTF_ARGS"), "1", StringComparison.Ordinal))
        {
            return false;
        }

        var filter = Environment.GetEnvironmentVariable("SHARPEMU_LOG_WIDE_PRINTF_FILTER");
        return string.IsNullOrEmpty(filter) || format.Contains(filter, StringComparison.Ordinal);
    }

    private static void TracePrintfStringArgument(CpuContext ctx, string lengthMod, ulong address)
    {
        if (!ShouldTraceWidePrintfArgs(lengthMod == "l" ? "%ls" : "%s"))
        {
            return;
        }

        var widePreview = "<not-wide>";
        if (address != 0 && TryReadWideCString(ctx, address, 64, out var wideUnits))
        {
            widePreview = SanitizeTracePreview(DecodeWideUnits(wideUnits), 64);
        }
        else if (address == 0)
        {
            widePreview = "<null>";
        }
        else
        {
            widePreview = "<unreadable>";
        }

        var utf8Preview = "<null>";
        if (address != 0 && TryReadCString(ctx, address, 128, out var utf8Bytes))
        {
            utf8Preview = SanitizeTracePreview(Encoding.UTF8.GetString(utf8Bytes), 64);
        }
        else if (address != 0)
        {
            utf8Preview = "<unreadable>";
        }

        var rawPreview = "<null>";
        if (address != 0)
        {
            Span<byte> raw = stackalloc byte[32];
            rawPreview = TryReadCompat(ctx, address, raw)
                ? Convert.ToHexString(raw).ToLowerInvariant()
                : "<unreadable>";
        }

        Console.Error.WriteLine(
            $"[LOADER][TRACE] printf-arg %{lengthMod}s addr=0x{address:X16} wide='{widePreview}' utf8='{utf8Preview}' raw={rawPreview}");
    }

    private static string SanitizeTracePreview(string value, int maxLength)
    {
        if (string.IsNullOrEmpty(value))
        {
            return value;
        }

        var sanitized = value
            .Replace("\r", "\\r", StringComparison.Ordinal)
            .Replace("\n", "\\n", StringComparison.Ordinal)
            .Replace("\t", "\\t", StringComparison.Ordinal);
        return sanitized.Length > maxLength
            ? sanitized[..maxLength] + "..."
            : sanitized;
    }

    private readonly record struct PosixTm(
        int Second,
        int Minute,
        int Hour,
        int Day,
        int Month,
        int Year,
        int WeekDay,
        int YearDay,
        int IsDst)
    {
        public DateTime ToDateTime()
        {
            var year = Math.Clamp(1900 + Year, 1, 9999);
            var month = Math.Clamp(Month + 1, 1, 12);
            var day = Math.Clamp(Day, 1, DateTime.DaysInMonth(year, month));
            var hour = Math.Clamp(Hour, 0, 23);
            var minute = Math.Clamp(Minute, 0, 59);
            var second = Math.Clamp(Second, 0, 60);
            if (second == 60)
            {
                second = 59;
            }

            return new DateTime(year, month, day, hour, minute, second, DateTimeKind.Unspecified);
        }
    }

    private static bool TryReadPosixTm(CpuContext ctx, ulong address, out PosixTm tm)
    {
        tm = default;
        if (address == 0)
        {
            return false;
        }

        Span<byte> bytes = stackalloc byte[9 * sizeof(int)];
        if (!TryReadCompat(ctx, address, bytes))
        {
            return false;
        }

        tm = new PosixTm(
            BinaryPrimitives.ReadInt32LittleEndian(bytes[0..4]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[4..8]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[8..12]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[12..16]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[16..20]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[20..24]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[24..28]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[28..32]),
            BinaryPrimitives.ReadInt32LittleEndian(bytes[32..36]));
        return true;
    }

    private static string FormatWcsftime(string format, PosixTm tm)
    {
        var timestamp = tm.ToDateTime();
        var culture = CultureInfo.InvariantCulture;
        var builder = new StringBuilder(format.Length + 16);
        for (var i = 0; i < format.Length; i++)
        {
            var ch = format[i];
            if (ch != '%' || i + 1 >= format.Length)
            {
                builder.Append(ch);
                continue;
            }

            i++;
            builder.Append(format[i] switch
            {
                '%' => "%",
                'a' => timestamp.ToString("ddd", culture),
                'A' => timestamp.ToString("dddd", culture),
                'b' or 'h' => timestamp.ToString("MMM", culture),
                'B' => timestamp.ToString("MMMM", culture),
                'c' => timestamp.ToString("ddd MMM dd HH:mm:ss yyyy", culture),
                'd' => timestamp.ToString("dd", culture),
                'e' => timestamp.Day.ToString().PadLeft(2, ' '),
                'F' => timestamp.ToString("yyyy-MM-dd", culture),
                'H' => timestamp.ToString("HH", culture),
                'I' => timestamp.ToString("hh", culture),
                'j' => timestamp.DayOfYear.ToString("D3", culture),
                'm' => timestamp.ToString("MM", culture),
                'M' => timestamp.ToString("mm", culture),
                'n' => "\n",
                'p' => timestamp.ToString("tt", culture),
                'R' => timestamp.ToString("HH:mm", culture),
                'S' => timestamp.ToString("ss", culture),
                't' => "\t",
                'T' => timestamp.ToString("HH:mm:ss", culture),
                'u' => (((int)timestamp.DayOfWeek + 6) % 7 + 1).ToString(culture),
                'w' => ((int)timestamp.DayOfWeek).ToString(culture),
                'x' => timestamp.ToString("MM/dd/yy", culture),
                'X' => timestamp.ToString("HH:mm:ss", culture),
                'y' => timestamp.ToString("yy", culture),
                'Y' => timestamp.ToString("yyyy", culture),
                'Z' => tm.IsDst == 0 ? "UTC" : "DST",
                'z' => "+0000",
                _ => "%" + format[i]
            });
        }

        return builder.ToString();
    }

    private static void TraceLibcAllocation(
        CpuContext ctx,
        string operation,
        ulong size,
        ulong alignment = 0,
        ulong count = 0,
        ulong existingAddress = 0,
        ulong resultAddress = 0,
        int? errorCode = null)
    {
        if (!LogLibcAllocations)
        {
            return;
        }

        var returnRip = 0UL;
        var stackPointer = ctx[CpuRegister.Rsp];
        if (stackPointer != 0)
        {
            _ = ctx.TryReadUInt64(stackPointer, out returnRip);
        }

        Console.Error.WriteLine(
            $"[LOADER][TRACE] {operation}: ret=0x{returnRip:X16} size=0x{size:X16} count=0x{count:X16} align=0x{alignment:X16} in=0x{existingAddress:X16} result=0x{resultAddress:X16} errno={(errorCode.HasValue ? errorCode.Value : 0)}");
    }

    internal static byte[] FormatBytesFromVarArgs(CpuContext ctx, byte[] format, int firstGpArgIndex)
    {
        var argumentSource = new RegisterPrintfArgumentSource(ctx, Math.Max(0, firstGpArgIndex));
        return FormatBytes(ctx, format, ref argumentSource);
    }

    // Narrow output is formatted with one char per byte, so precisions, widths, %n and the result count bytes as they do
    // on the console, and bytes that are not UTF-8 pass through unchanged.
    private static byte[] FormatBytes<TArgumentSource>(CpuContext ctx, byte[] format, ref TArgumentSource argumentSource)
        where TArgumentSource : struct, IPrintfArgumentSource =>
        Encoding.Latin1.GetBytes(FormatString(ctx, Encoding.Latin1.GetString(format), ref argumentSource, wideOutput: false));

    // Wide text as the UTF-8 bytes of narrow output, one char each. A precision limits the bytes and splits no character.
    private static string EncodeForNarrowOutput(string text, int precision)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var length = bytes.Length;
        if (precision >= 0 && precision < length)
        {
            length = precision;
            while (length > 0 && (bytes[length] & 0xC0) == 0x80)
            {
                length--;
            }
        }

        return Encoding.Latin1.GetString(bytes, 0, length);
    }

    [ThreadStatic]
    private static StringBuilder? _formatBuilder;

    // printf length modifier collapsed to the widths our conversions care about.
    // Kept as an enum rather than a per-argument substring so the hot format
    // loop avoids a string allocation and string comparisons on every spec.
    private enum PrintfLength
    {
        None,
        Char,   // hh
        Short,  // h
        Long,   // l / ll / j / z / t / L
    }

    private static string FormatString<TArgumentSource>(
        CpuContext ctx,
        string format,
        ref TArgumentSource argumentSource,
        bool wideOutput)
        where TArgumentSource : struct, IPrintfArgumentSource
    {
        // printf formatting is one of the hottest HLE paths during loading, so
        // reuse a per-thread builder and append literal runs as spans instead of
        // allocating a builder and appending char-by-char on every call.
        var sb = _formatBuilder ??= new StringBuilder(256);
        sb.Clear();
        if (sb.Capacity < format.Length + 32)
        {
            sb.EnsureCapacity(format.Length + 32);
        }

        for (var i = 0; i < format.Length; i++)
        {
            if (format[i] != '%')
            {
                var literalStart = i;
                while (i < format.Length && format[i] != '%')
                {
                    i++;
                }

                sb.Append(format.AsSpan(literalStart, i - literalStart));
                i--;
                continue;
            }

            i++;
            if (i >= format.Length)
            {
                sb.Append('%');
                break;
            }

            var leftAlign = false;
            var showSign = false;
            var spaceForSign = false;
            var padWithZero = false;
            var alternateForm = false;

            while (i < format.Length)
            {
                switch (format[i])
                {
                    case '-': leftAlign = true; i++; continue;
                    case '+': showSign = true; i++; continue;
                    case ' ': spaceForSign = true; i++; continue;
                    case '0': padWithZero = true; i++; continue;
                    case '#': alternateForm = true; i++; continue;
                }
                break;
            }

            var width = 0;
            if (i < format.Length && format[i] == '*')
            {
                width = unchecked((int)argumentSource.NextGpArg());
                i++;
                if (width < 0)
                {
                    leftAlign = true;
                    width = -width;
                }
            }
            else if (i < format.Length && char.IsDigit(format[i]))
            {
                while (i < format.Length && char.IsDigit(format[i]))
                {
                    width = width * 10 + (format[i] - '0');
                    i++;
                }
            }

            var precision = -1;
            if (i < format.Length && format[i] == '.')
            {
                i++;
                if (i < format.Length && format[i] == '*')
                {
                    precision = unchecked((int)argumentSource.NextGpArg());
                    i++;
                }
                else if (i < format.Length && char.IsDigit(format[i]))
                {
                    precision = 0;
                    while (i < format.Length && char.IsDigit(format[i]))
                    {
                        precision = precision * 10 + (format[i] - '0');
                        i++;
                    }
                }
                else
                {
                    precision = 0;
                }
            }

            var lengthMod = PrintfLength.None;
            if (i < format.Length)
            {
                if (i + 1 < format.Length && format[i] == 'h' && format[i + 1] == 'h')
                {
                    lengthMod = PrintfLength.Char;
                    i += 2;
                }
                else if (i + 1 < format.Length && format[i] == 'l' && format[i + 1] == 'l')
                {
                    lengthMod = PrintfLength.Long;
                    i += 2;
                }
                else if (format[i] == 'h')
                {
                    lengthMod = PrintfLength.Short;
                    i++;
                }
                else if (format[i] is 'l' or 'j' or 'z' or 't' or 'L')
                {
                    lengthMod = PrintfLength.Long;
                    i++;
                }
            }

            if (i >= format.Length)
            {
                sb.Append('%');
                break;
            }

            var specifier = format[i];

            switch (specifier)
            {
                case '%':
                    sb.Append('%');
                    break;

                case 'd':
                case 'i':
                    {
                        long value = lengthMod switch
                        {
                            PrintfLength.Char => unchecked((sbyte)argumentSource.NextGpArg()),
                            PrintfLength.Short => unchecked((short)argumentSource.NextGpArg()),
                            PrintfLength.Long => unchecked((long)argumentSource.NextGpArg()),
                            _ => unchecked((int)argumentSource.NextGpArg())
                        };

                        var digits = value.ToString(CultureInfo.InvariantCulture);
                        var sign = value < 0 ? "-" : showSign ? "+" : spaceForSign ? " " : "";
                        AppendNumber(sb, sign, value < 0 ? digits.AsSpan(1) : digits, precision, width, leftAlign, padWithZero);
                    }
                    break;

                case 'u':
                    {
                        ulong value = lengthMod switch
                        {
                            PrintfLength.Char => (byte)argumentSource.NextGpArg(),
                            PrintfLength.Short => (ushort)argumentSource.NextGpArg(),
                            PrintfLength.Long => argumentSource.NextGpArg(),
                            _ => (uint)argumentSource.NextGpArg()
                        };

                        AppendNumber(sb, "", value.ToString(CultureInfo.InvariantCulture), precision, width, leftAlign, padWithZero);
                    }
                    break;

                case 'x':
                case 'X':
                    {
                        ulong value = lengthMod switch
                        {
                            PrintfLength.Char => (byte)argumentSource.NextGpArg(),
                            PrintfLength.Short => (ushort)argumentSource.NextGpArg(),
                            PrintfLength.Long => argumentSource.NextGpArg(),
                            _ => (uint)argumentSource.NextGpArg()
                        };

                        var prefix = !alternateForm || value == 0 ? "" : specifier == 'x' ? "0x" : "0X";
                        var digits = value.ToString(specifier == 'x' ? "x" : "X", CultureInfo.InvariantCulture);
                        AppendNumber(sb, prefix, digits, precision, width, leftAlign, padWithZero);
                    }
                    break;

                case 'o':
                    {
                        ulong value = lengthMod switch
                        {
                            PrintfLength.Char => (byte)argumentSource.NextGpArg(),
                            PrintfLength.Short => (ushort)argumentSource.NextGpArg(),
                            PrintfLength.Long => argumentSource.NextGpArg(),
                            _ => (uint)argumentSource.NextGpArg()
                        };

                        // '#' makes the first digit a zero, which a longer precision or the value 0 already does.
                        var digits = Convert.ToString((long)value, 8);
                        var needsZero = value == 0 ? precision == 0 : precision <= digits.Length;
                        AppendNumber(sb, alternateForm && needsZero ? "0" : "", digits, precision, width, leftAlign, padWithZero);
                    }
                    break;

                case 'p':
                    {
                        // The console's libc prints bare lower-case hex, 0 for a null pointer.
                        var digits = argumentSource.NextGpArg().ToString("x", CultureInfo.InvariantCulture);
                        AppendNumber(sb, "", digits, precision, width, leftAlign, padWithZero);
                    }
                    break;

                case 'S':
                    // BSD printf's %S is %ls, including for the wide-output family.
                    lengthMod = PrintfLength.Long;
                    goto case 's';

                case 's':
                    {
                        // A string with a precision needs no terminator: what follows it may not be mapped. A wide
                        // output's narrow string is measured in characters, whose bytes are not known beforehand.
                        var longest = precision < 0 || (wideOutput && lengthMod != PrintfLength.Long) ? 1_048_576UL : (ulong)precision;
                        var strAddr = argumentSource.NextGpArg();
                        TracePrintfStringArgument(ctx, lengthMod == PrintfLength.Long ? "l" : "", strAddr);
                        if (strAddr == 0)
                        {
                            sb.Append(PadString("(null)", width, leftAlign, false));
                        }
                        else if (lengthMod == PrintfLength.Long)
                        {
                            if (TryReadWideCString(ctx, strAddr, longest, out var wideUnits))
                            {
                                var str = DecodeWideUnits(wideUnits);
                                if (!wideOutput)
                                    str = EncodeForNarrowOutput(str, precision);
                                else if (precision >= 0 && str.Length > precision)
                                    str = str.Substring(0, precision);
                                sb.Append(PadString(str, width, leftAlign, false));
                            }
                            else
                            {
                                sb.Append("(null)");
                            }
                        }
                        else if (TryReadCString(ctx, strAddr, longest, out var strBytes))
                        {
                            var str = (wideOutput ? Encoding.UTF8 : Encoding.Latin1).GetString(strBytes);
                            if (precision >= 0 && str.Length > precision)
                                str = str.Substring(0, precision);
                            sb.Append(PadString(str, width, leftAlign, false));
                        }
                        else
                        {
                            sb.Append("(null)");
                        }
                    }
                    break;

                case 'c':
                    {
                        string renderedChar;
                        if (lengthMod == PrintfLength.Long)
                        {
                            var scalar = unchecked((ushort)argumentSource.NextGpArg());
                            renderedChar = TryConvertWideScalarToString(scalar, out var wideCharText)
                                ? wideOutput ? wideCharText : EncodeForNarrowOutput(wideCharText, precision: -1)
                                : "?";
                        }
                        else
                        {
                            renderedChar = ((char)(byte)argumentSource.NextGpArg()).ToString();
                        }

                        sb.Append(PadString(renderedChar, width, leftAlign, false));
                    }
                    break;

                case 'f':
                case 'F':
                case 'e':
                case 'E':
                case 'g':
                case 'G':
                    {
                        var value = argumentSource.NextFloatArg();
                        var sign = double.IsNegative(value) ? "-" : showSign ? "+" : spaceForSign ? " " : "";
                        var text = FormatFloat(Math.Abs(value), specifier, precision, alternateForm);
                        AppendNumber(sb, sign, text, precision: -1, width, leftAlign, padWithZero && double.IsFinite(value));
                    }
                    break;

                case 'n':
                    {
                        var addr = argumentSource.NextGpArg();
                        if (addr != 0)
                        {
                            _ = TryWriteInt32(ctx, addr, sb.Length);
                        }
                    }
                    break;

                default:
                    sb.Append('%');
                    sb.Append(specifier);
                    break;
            }
        }

        return sb.ToString();
    }

    private static ulong ReadStackArg(CpuContext ctx, ulong offset)
    {
        var rsp = ctx[CpuRegister.Rsp];
        if (!ctx.TryReadUInt64(rsp + offset + 8, out var value)) // +8 to skip return address
        {
            return 0;
        }
        return value;
    }

    // The precision is the least number of digits, and with one the '0' flag is ignored; zeros of either kind go between
    // the sign or prefix and the digits. The value 0 with precision 0 has no digits.
    private static void AppendNumber(
        StringBuilder sb,
        string prefix,
        ReadOnlySpan<char> digits,
        int precision,
        int width,
        bool leftAlign,
        bool padWithZero)
    {
        if (precision == 0 && digits is "0")
        {
            digits = default;
        }

        var zeros = Math.Max(0, precision - digits.Length);
        var padding = Math.Max(0, width - prefix.Length - zeros - digits.Length);
        if (padWithZero && !leftAlign && precision < 0)
        {
            zeros = padding;
            padding = 0;
        }

        sb.Append(' ', leftAlign ? 0 : padding)
            .Append(prefix)
            .Append('0', zeros)
            .Append(digits)
            .Append(' ', leftAlign ? padding : 0);
    }

    private static string PadString(string str, int width, bool leftAlign, bool padWithZero)
    {
        if (width <= str.Length)
            return str;

        var padChar = padWithZero ? '0' : ' ';
        var padLength = width - str.Length;
        var padding = new string(padChar, padLength);

        return leftAlign ? str + padding : padding + str;
    }

    private interface IPrintfArgumentSource
    {
        ulong NextGpArg();

        double NextFloatArg();
    }

    private struct RegisterPrintfArgumentSource : IPrintfArgumentSource
    {
        private readonly CpuContext _ctx;
        private int _gpIndex;
        private int _fpIndex;
        private int _stackIndex;

        public RegisterPrintfArgumentSource(CpuContext ctx, int gpIndex)
        {
            _ctx = ctx;
            _gpIndex = gpIndex;
            _fpIndex = 0;
            _stackIndex = 0;
        }

        public ulong NextGpArg()
        {
            var index = _gpIndex;
            if (index < 6)
            {
                _gpIndex++;
                return index switch
                {
                    0 => _ctx[CpuRegister.Rdi],
                    1 => _ctx[CpuRegister.Rsi],
                    2 => _ctx[CpuRegister.Rdx],
                    3 => _ctx[CpuRegister.Rcx],
                    4 => _ctx[CpuRegister.R8],
                    _ => _ctx[CpuRegister.R9],
                };
            }

            return ReadStackArg(_ctx, (ulong)(_stackIndex++) * 8);
        }

        public double NextFloatArg()
        {
            ulong bits;
            if (_fpIndex < 8)
            {
                _ctx.GetXmmRegister(_fpIndex++, out bits, out _);
            }
            else
            {
                bits = ReadStackArg(_ctx, (ulong)(_stackIndex++) * 8);
            }

            return BitConverter.Int64BitsToDouble(unchecked((long)bits));
        }
    }

    private struct SysVAmd64VaListCursor : IPrintfArgumentSource
    {
        private const uint GpSaveAreaLimit = 48;
        private const uint FpSaveAreaLimit = 176;

        private readonly CpuContext _ctx;
        private readonly ulong _vaListAddress;
        private uint _gpOffset;
        private uint _fpOffset;
        private ulong _overflowArgArea;
        private readonly ulong _regSaveArea;

        public SysVAmd64VaListCursor(
            CpuContext ctx,
            ulong vaListAddress,
            uint gpOffset,
            uint fpOffset,
            ulong overflowArgArea,
            ulong regSaveArea)
        {
            _ctx = ctx;
            _vaListAddress = vaListAddress;
            _gpOffset = gpOffset;
            _fpOffset = fpOffset;
            _overflowArgArea = overflowArgArea;
            _regSaveArea = regSaveArea;
        }

        public ulong NextGpArg()
        {
            ulong readAddress;
            if (_regSaveArea != 0 && _gpOffset <= GpSaveAreaLimit - 8)
            {
                readAddress = _regSaveArea + _gpOffset;
                _gpOffset += 8;
            }
            else
            {
                readAddress = _overflowArgArea;
                _overflowArgArea += 8;
            }

            return TryReadUInt64Compat(_ctx, readAddress, out var value) ? value : 0;
        }

        public double NextFloatArg()
        {
            ulong readAddress;
            if (_regSaveArea != 0 && _fpOffset <= FpSaveAreaLimit - 16)
            {
                readAddress = _regSaveArea + _fpOffset;
                _fpOffset += 16;
            }
            else
            {
                readAddress = _overflowArgArea;
                _overflowArgArea += 8;
            }

            return TryReadUInt64Compat(_ctx, readAddress, out var rawBits)
                ? BitConverter.Int64BitsToDouble(unchecked((long)rawBits))
                : 0.0;
        }

        public uint GpOffset => _gpOffset;

        public uint FpOffset => _fpOffset;

        public ulong OverflowArgArea => _overflowArgArea;

        public ulong RegSaveArea => _regSaveArea;
    }



    private static bool TryReserveGuestVirtualRange(
        CpuContext ctx,
        ulong desiredAddress,
        ulong length,
        int protection,
        ulong alignment,
        out ulong mappedAddress)
    {
        var executable = (protection & OrbisProtCpuExec) != 0;
        return KernelVirtualRangeAllocator.TryReserve(
            ctx,
            desiredAddress,
            length,
            executable,
            alignment,
            allowSearch: true,
            allowAllocateAtAlternative: false,
            "reserve range",
            out mappedAddress);
    }



    private static FileAccess ResolveOpenAccess(int flags)
    {
        if ((flags & O_RDWR) == O_RDWR)
        {
            return FileAccess.ReadWrite;
        }

        if ((flags & O_WRONLY) == O_WRONLY)
        {
            return FileAccess.Write;
        }

        return FileAccess.Read;
    }

    private static FileMode ResolveOpenMode(int flags, FileAccess access)
    {
        var create = (flags & O_CREAT) != 0;
        var truncate = (flags & O_TRUNC) != 0;
        if (create && (flags & O_EXCL) != 0)
        {
            return FileMode.CreateNew;
        }

        if (create && truncate)
        {
            return FileMode.Create;
        }

        if (create)
        {
            return FileMode.OpenOrCreate;
        }

        if (truncate)
        {
            return access == FileAccess.Read ? FileMode.Open : FileMode.Truncate;
        }

        return FileMode.Open;
    }

    // Resolution is pure text work plus a per-component reparse-point check, but a
    // resource streamer resolves the same paths hundreds of thousands of times through
    // sceKernelAprResolveFilepathsToIdsAndFileSizes. Memoize the mapping and drop it
    // whenever the mount table changes, which is the only input that can change an
    // already-computed answer.
    // Each entry records the mount-root configuration it was computed under, so a
    // host configuration change cannot serve a stale answer.
    private static readonly ConcurrentDictionary<string, (string Root, string Path, bool ReadOnly)> _resolvedGuestPaths =
        new(StringComparer.Ordinal);
    private const int ResolvedGuestPathCacheLimit = 1 << 20;
    // ConcurrentDictionary.Count takes every bucket lock, which on a path resolved by
    // a dozen guest threads at once costs far more than the resolution it guards.
    private static int _resolvedGuestPathCount;

    internal static void InvalidateResolvedGuestPaths()
    {
        _resolvedGuestPaths.Clear();
        Interlocked.Exchange(ref _resolvedGuestPathCount, 0);
    }

    // Every mount root a built-in branch can use. Resolution depends on nothing else
    // that changes at runtime (the mount table clears the cache itself), so a memoized
    // answer stays valid exactly as long as this token does.
    private static string RootConfigurationToken() =>
        string.Concat(
            Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR"), "|",
            Environment.GetEnvironmentVariable("SHARPEMU_HOSTAPP_DIR"), "|",
            Environment.GetEnvironmentVariable("SHARPEMU_HOST_DIR"), "|",
            Environment.GetEnvironmentVariable("SHARPEMU_DEVLOG_APP_DIR"), "|",
            Environment.GetEnvironmentVariable("SHARPEMU_TEMP0_DIR"), "|",
            Environment.GetEnvironmentVariable("SHARPEMU_DOWNLOAD0_DIR"), "|",
            Environment.GetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR"));

    public static string ResolveGuestPath(string guestPath) => ResolveGuestPath(guestPath, out _);

    private static string ResolveGuestPath(string guestPath, out bool readOnly)
    {
        if (string.IsNullOrWhiteSpace(guestPath))
        {
            readOnly = false;
            return guestPath;
        }

        return ResolveGuestPath(guestPath, RootConfigurationToken(), out readOnly);
    }

    /// <summary>
    /// <see cref="ResolveGuestPath(string)"/> under a root configuration the
    /// caller read once for a whole batch.
    /// </summary>
    /// <remarks>
    /// The token is six environment reads and a concatenation, which is most of
    /// what a memoized resolve costs. An APR batch resolves up to 1024 paths in
    /// one guest call, during which the host configuration cannot meaningfully
    /// change, so reading it per path only multiplied that cost by the batch size.
    /// </remarks>
    internal static string ResolveGuestPath(string guestPath, string roots) =>
        ResolveGuestPath(guestPath, roots, out _);

    private static string ResolveGuestPath(string guestPath, string roots, out bool readOnly)
    {
        readOnly = false;
        if (string.IsNullOrWhiteSpace(guestPath))
        {
            return guestPath;
        }

        guestPath = CollapseLeadingSlashes(ApplyGuestWorkingDirectory(guestPath));

        if (_resolvedGuestPaths.TryGetValue(guestPath, out var memoized) &&
            string.Equals(memoized.Root, roots, StringComparison.Ordinal))
        {
            readOnly = memoized.ReadOnly || IsOnArchiveMount(memoized.Path);
            return GameFileOverlay.ResolveFile(memoized.Path);
        }

        var profile = FileIoProfile.Begin();
        var resolved = ResolveGuestPathUncached(guestPath, out readOnly);
        FileIoProfile.End(FileIoProfile.Op.ResolvePath, profile);
        // Only a successful resolution is memoized: a denial is a containment
        // decision about the host filesystem's current shape, so it stays live.
        if (!string.IsNullOrEmpty(resolved) &&
            Volatile.Read(ref _resolvedGuestPathCount) < ResolvedGuestPathCacheLimit &&
            _resolvedGuestPaths.TryAdd(guestPath, (roots, resolved, readOnly)))
        {
            Interlocked.Increment(ref _resolvedGuestPathCount);
        }

        readOnly |= IsOnArchiveMount(resolved);
        return GameFileOverlay.ResolveFile(resolved);
    }

    private static bool IsOnArchiveMount(string path) => App0Archive.IsUnderMount(path);

    private static string ResolveGuestPathUncached(string guestPath, out bool readOnly)
    {
        if (TryResolveRegisteredGuestMount(guestPath, out var mountedPath, out var mountPrefixMatched, out readOnly))
        {
            return mountedPath;
        }

        // A registered mount claimed this path by prefix but denied it (failed
        // containment or a reparse point inside the mount). That denial is
        // authoritative: do NOT fall through to the built-in branches below,
        // which could re-resolve an overlapping prefix (e.g. a registered
        // "/app0" vs the built-in SHARPEMU_APP0_DIR branch) against a different
        // root and turn the denial back into a resolution.
        if (mountPrefixMatched)
        {
            return string.Empty;
        }

        if (guestPath.StartsWith("/devlog/app/", StringComparison.Ordinal))
        {
            var relative = NormalizeMountRelativePath(guestPath["/devlog/app/".Length..]);
            return CombineWithinMount(ResolveDevlogAppRoot(), relative);
        }

        if (guestPath.StartsWith("devlog/app/", StringComparison.Ordinal))
        {
            var relative = NormalizeMountRelativePath(guestPath["devlog/app/".Length..]);
            return CombineWithinMount(ResolveDevlogAppRoot(), relative);
        }

        if (string.Equals(guestPath, "/devlog/app", StringComparison.Ordinal) ||
            string.Equals(guestPath, "devlog/app", StringComparison.Ordinal))
        {
            return ResolveDevlogAppRoot();
        }

        if (guestPath.StartsWith("/temp0/", StringComparison.Ordinal))
        {
            var relative = NormalizeMountRelativePath(guestPath["/temp0/".Length..]);
            return CombineWithinMount(ResolveTemp0Root(), relative);
        }

        if (string.Equals(guestPath, "/temp0", StringComparison.Ordinal))
        {
            return ResolveTemp0Root();
        }

        if (guestPath.StartsWith("/download0/", StringComparison.Ordinal))
        {
            var relative = NormalizeMountRelativePath(guestPath["/download0/".Length..]);
            return CombineWithinMount(ResolveDownload0Root(), relative);
        }

        if (guestPath.StartsWith("download0/", StringComparison.Ordinal))
        {
            var relative = NormalizeMountRelativePath(guestPath["download0/".Length..]);
            return CombineWithinMount(ResolveDownload0Root(), relative);
        }

        if (string.Equals(guestPath, "/download0", StringComparison.Ordinal) ||
            string.Equals(guestPath, "download0", StringComparison.Ordinal))
        {
            return ResolveDownload0Root();
        }

        if (guestPath.StartsWith("/host/", StringComparison.OrdinalIgnoreCase))
        {
            var relative = NormalizeMountRelativePath(guestPath["/host/".Length..]);
            return CombineWithinMount(ResolveHostRoot(), relative);
        }

        if (guestPath.StartsWith("host/", StringComparison.OrdinalIgnoreCase))
        {
            var relative = NormalizeMountRelativePath(guestPath["host/".Length..]);
            return CombineWithinMount(ResolveHostRoot(), relative);
        }

        if (string.Equals(guestPath, "/host", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(guestPath, "host", StringComparison.OrdinalIgnoreCase))
        {
            return ResolveHostRoot();
        }

        if (guestPath.StartsWith("/hostapp/", StringComparison.OrdinalIgnoreCase))
        {
            var relative = NormalizeMountRelativePath(guestPath["/hostapp/".Length..]);
            return CombineWithinMount(ResolveHostappRoot(), relative);
        }

        if (guestPath.StartsWith("hostapp/", StringComparison.Ordinal))
        {
            var relative = NormalizeMountRelativePath(guestPath["hostapp/".Length..]);
            return CombineWithinMount(ResolveHostappRoot(), relative);
        }

        if (string.Equals(guestPath, "/hostapp", StringComparison.Ordinal) ||
            string.Equals(guestPath, "hostapp", StringComparison.Ordinal))
        {
            return ResolveHostappRoot();
        }

        var app0Root = ResolveApp0Root();
        if (!string.IsNullOrWhiteSpace(app0Root))
        {
            readOnly = !_writableApp0;
            // "$/" is the app-root spelling APR/AMPR asset tables use
            // (AmprFileRegistry); it stays. "\" is an ordinary filename
            // character on the PS5, so "$\" is not an alias.
            if (string.Equals(guestPath, "$", StringComparison.Ordinal) ||
                string.Equals(guestPath, "$/", StringComparison.Ordinal))
            {
                return app0Root;
            }

            if (guestPath.StartsWith("$/", StringComparison.Ordinal))
            {
                var relative = NormalizeMountRelativePath(guestPath[2..]);
                return CombineWithinMount(app0Root, relative);
            }

            if (string.Equals(guestPath, "/app0", StringComparison.Ordinal) ||
                string.Equals(guestPath, "app0", StringComparison.Ordinal))
            {
                return app0Root;
            }

            if (guestPath.StartsWith("/app0/", StringComparison.Ordinal))
            {
                var relative = NormalizeMountRelativePath(guestPath["/app0/".Length..]);
                return CombineWithinMount(app0Root, relative);
            }

            if (guestPath.StartsWith("app0/", StringComparison.Ordinal))
            {
                var relative = NormalizeMountRelativePath(guestPath["app0/".Length..]);
                return CombineWithinMount(app0Root, relative);
            }

            if (string.Equals(guestPath, "/contents", StringComparison.Ordinal))
            {
                return CombineWithinMount(app0Root, "contents");
            }

            if (guestPath.StartsWith("/contents/", StringComparison.Ordinal))
            {
                var relative = NormalizeMountRelativePath(guestPath[1..]);
                return CombineWithinMount(app0Root, relative);
            }

            if (!Path.IsPathFullyQualified(guestPath) &&
                !guestPath.StartsWith("/", StringComparison.Ordinal) &&
                !guestPath.StartsWith("\\", StringComparison.Ordinal))
            {
                var relative = NormalizeMountRelativePath(guestPath);
                return CombineWithinMount(app0Root, relative);
            }
        }

        // Default-deny: a guest path that matched no mount prefix must NOT be
        // handed back verbatim as a host path. Returning it raw let any absolute
        // guest path address the host filesystem directly ("/etc/passwd",
        // "C:\\Windows\\...") because it is already fully qualified and skips the
        // relative-path app0 fallback above. Callers treat an empty host path as
        // "resolves to nothing" and fail the syscall with NOT_FOUND.
        return string.Empty;
    }

    private static bool TryResolveRegisteredGuestMount(
        string guestPath,
        out string hostPath,
        out bool mountPrefixMatched,
        out bool readOnly)
    {
        readOnly = false;
        hostPath = string.Empty;
        mountPrefixMatched = false;
        var normalizedGuestPath = NormalizeGuestStatCachePath(guestPath);
        if (normalizedGuestPath is null)
        {
            return false;
        }

        string? matchedMountPoint = null;
        string? matchedHostRoot = null;
        lock (_guestMountGate)
        {
            foreach (var (mountPoint, hostRoot) in _guestMounts)
            {
                if ((string.Equals(normalizedGuestPath, mountPoint, StringComparison.Ordinal) ||
                     (normalizedGuestPath.Length > mountPoint.Length &&
                      normalizedGuestPath.StartsWith(mountPoint, StringComparison.Ordinal) &&
                      normalizedGuestPath[mountPoint.Length] == '/')) &&
                    (matchedMountPoint is null || mountPoint.Length > matchedMountPoint.Length))
                {
                    matchedMountPoint = mountPoint;
                    matchedHostRoot = hostRoot;
                    readOnly = _readOnlyGuestMounts.Contains(mountPoint);
                }
            }
        }

        if (matchedMountPoint is null || matchedHostRoot is null)
        {
            return false;
        }

        // A registered mount owns this prefix. Whatever the outcome below
        // (containment or reparse denial), the caller must NOT fall through to a
        // built-in branch for the same prefix, or a denied path could be
        // re-resolved against a different root.
        mountPrefixMatched = true;

        var relativePath = normalizedGuestPath[matchedMountPoint.Length..].TrimStart('/');
        string candidate;
        try
        {
            candidate = Path.GetFullPath(Path.Combine(
                matchedHostRoot,
                NormalizeMountRelativePath(relativePath)));
        }
        catch (Exception ex) when (
            ex is IOException or ArgumentException or NotSupportedException)
        {
            // The relative part comes from an untrusted guest path; a crafted
            // over-long or invalid path can make GetFullPath throw. Fail closed
            // rather than propagate out of ResolveGuestPath (which callers invoke
            // outside their try blocks).
            return false;
        }

        var rootWithSeparator = Path.TrimEndingDirectorySeparator(matchedHostRoot) + Path.DirectorySeparatorChar;
        // Host-semantics comparison: an ignore-case check on a case-sensitive
        // host would let a relative path escape into a sibling directory that
        // differs from the mount root only by case (root ".../Save" vs
        // sibling ".../save").
        if (!string.Equals(candidate, matchedHostRoot, HostFsPath.Comparison) &&
            !candidate.StartsWith(rootWithSeparator, HostFsPath.Comparison))
        {
            return false;
        }

        // Textual containment does not follow symlinks/junctions; refuse a
        // reparse point planted inside the mount that would redirect onto the
        // host filesystem. See EscapesMountViaReparsePoint.
        if (EscapesMountViaReparsePoint(Path.GetFullPath(matchedHostRoot), candidate))
        {
            return false;
        }

        hostPath = candidate;
        return true;
    }

    private static string? ResolveApp0Root()
    {
        var cached = Volatile.Read(ref _cachedApp0Root);
        if (!string.IsNullOrWhiteSpace(cached))
        {
            return cached;
        }

        var configured = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
        if (string.IsNullOrWhiteSpace(configured))
        {
            return null;
        }

        Interlocked.CompareExchange(ref _cachedApp0Root, configured, null);
        return _cachedApp0Root;
    }

    // Resolves "." and ".." inside a mount-relative guest path and clamps the
    // result at the mount root, so a guest path can never escape into the host
    // filesystem. Unreal Engine titles depend on this: their base directory is
    // <app>/binaries/<platform>, so they address content with "../../../"
    // prefixes that land back inside /app0 on real hardware. Combining those
    // raw against the app0 root walked out of the game folder entirely, so the
    // title enumerated an unrelated host directory and never found its .pak files.
    private static string NormalizeMountRelativePath(string relativePath)
    {
        if (IsPlainMountRelativePath(relativePath))
        {
            // Nothing to drop or clamp: the joined segments are the input itself.
            return Path.DirectorySeparatorChar == '/'
                ? relativePath
                : relativePath.Replace('/', Path.DirectorySeparatorChar);
        }

        var segments = relativePath.Split(
            new[] { '/', '\\' },
            StringSplitOptions.RemoveEmptyEntries);
        var resolved = new List<string>(segments.Length);
        foreach (var segment in segments)
        {
            if (segment == ".")
            {
                continue;
            }

            if (segment == "..")
            {
                if (resolved.Count > 0)
                {
                    resolved.RemoveAt(resolved.Count - 1);
                }

                continue;
            }

            resolved.Add(segment);
        }

        return string.Join(Path.DirectorySeparatorChar, resolved);
    }

    // True when splitting on '/' and '\\' yields only ordinary names: no empty,
    // "." or ".." segment and no '\\' to re-separate. Such a path normalizes to
    // itself, which is what nearly every asset path a title resolves looks like.
    private static bool IsPlainMountRelativePath(string relativePath)
    {
        if (relativePath.Length == 0 || relativePath.Contains('\\'))
        {
            return false;
        }

        var rest = relativePath.AsSpan();
        while (true)
        {
            var separator = rest.IndexOf('/');
            var segment = separator < 0 ? rest : rest[..separator];
            if (segment.Length == 0 || segment is "." or "..")
            {
                return false;
            }

            if (separator < 0)
            {
                return true;
            }

            rest = rest[(separator + 1)..];
        }
    }

    // Combines a mount-relative guest path onto a built-in mount root and
    // re-verifies the result stays under that root. NormalizeMountRelativePath
    // strips "." / ".." but splits only on separators, so a drive-qualified
    // token like "C:" survives as a segment; Path.Combine then DISCARDS the
    // mount root because its second argument is drive-rooted, yielding a raw
    // host path such as "C:\Windows\...". Re-resolving with Path.GetFullPath and
    // checking containment (the same guard TryResolveRegisteredGuestMount uses)
    // rejects that escape. Returns string.Empty on denial, which callers treat
    // as an unresolved path.
    private static string CombineWithinMount(string mountRoot, string relative)
    {
        string fullRoot;
        string candidate;
        try
        {
            fullRoot = _fullMountRoots.GetOrAdd(mountRoot, static root => Path.GetFullPath(root));
            candidate = Path.GetFullPath(Path.Combine(fullRoot, relative));
        }
        catch (Exception ex) when (
            ex is IOException or ArgumentException or NotSupportedException)
        {
            // The relative part comes from an untrusted guest path; a crafted
            // over-long or invalid path can make GetFullPath throw. Fail closed
            // rather than propagate out of ResolveGuestPath (which callers invoke
            // outside their try blocks).
            return string.Empty;
        }

        // StartsWith(root + separator), without building that string per call.
        var trimmedRoot = Path.TrimEndingDirectorySeparator(fullRoot);
        if (!string.Equals(candidate, fullRoot, HostFsPath.Comparison) &&
            !(candidate.Length > trimmedRoot.Length &&
              candidate.StartsWith(trimmedRoot, HostFsPath.Comparison) &&
              candidate[trimmedRoot.Length] == Path.DirectorySeparatorChar))
        {
            return string.Empty;
        }

        if (EscapesMountViaReparsePoint(fullRoot, candidate))
        {
            return string.Empty;
        }

        return candidate;
    }

    // Lexical containment (Path.GetFullPath + StartsWith) proves the TEXTUAL
    // path stays under the mount root, but it does not follow symlinks or
    // Windows junctions. A malicious game dump can plant a reparse point inside
    // an otherwise-contained mount (e.g. "/app0/link" -> "/") so that
    // "/app0/link/etc/passwd" passes the textual check yet resolves onto the
    // host filesystem. Walk each already-existing component from the mount root
    // down to the candidate and refuse if any is a reparse point. Components
    // that do not yet exist (e.g. an O_CREAT target and its parents) carry no
    // link to follow and are simply skipped. Mirrors the reparse rejection in
    // AvPlayerExports.TryResolveSandboxedFile.
    // NAME_MAX on every filesystem the host can mount here (APFS, HFS+, ext4,
    // NTFS all stop at 255).
    private const int MaxHostPathComponentLength = 255;

    private static readonly ConcurrentDictionary<string, string> _canonicalMountRoots = new(StringComparer.Ordinal);

    /// <summary>
    /// Whether the link at <paramref name="linkPath"/> resolves to a path
    /// inside <paramref name="mountRoot"/> once every link on the way is
    /// followed. A loop resolves to nothing on the host, so it cannot escape;
    /// stat reports it as ELOOP.
    /// </summary>
    private static bool SymlinkStaysInsideMount(string mountRoot, string linkPath)
    {
        var root = _canonicalMountRoots.GetOrAdd(mountRoot, static path => CanonicalizeHostPath(path) ?? path);
        var target = CanonicalizeHostPath(linkPath);
        if (target is null)
        {
            return true;
        }

        var rootTrimmed = Path.TrimEndingDirectorySeparator(root);
        return target.Equals(rootTrimmed, HostFsPath.Comparison) ||
               target.StartsWith(rootTrimmed + Path.DirectorySeparatorChar, HostFsPath.Comparison);
    }

    /// <summary>
    /// realpath(3) in managed code: the path with every symbolic link (and
    /// "." / "..") resolved, component by component. Components that do not
    /// exist are kept literally. Null when more than MAXSYMLINKS links are
    /// followed (a loop).
    /// </summary>
    internal static string? CanonicalizeHostPath(string path)
    {
        string full;
        try
        {
            full = Path.GetFullPath(path);
        }
        catch (Exception ex) when (ex is ArgumentException or IOException or NotSupportedException)
        {
            return null;
        }

        var separators = new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar };
        var current = Path.GetPathRoot(full) ?? "/";
        var root = current;
        var pending = new Queue<string>(full[root.Length..].Split(separators, StringSplitOptions.RemoveEmptyEntries));
        var hops = 0;
        while (pending.Count > 0)
        {
            var segment = pending.Dequeue();
            if (segment == ".")
            {
                continue;
            }

            if (segment == "..")
            {
                current = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(current)) ?? root;
                continue;
            }

            var next = Path.Combine(current, segment);
            string? linkText;
            try
            {
                linkText = new FileInfo(next).LinkTarget;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
            {
                linkText = null;
            }

            if (linkText is null)
            {
                current = next;
                continue;
            }

            if (++hops > MaxSymlinkDepth)
            {
                return null;
            }

            // Re-walk the link text from the directory holding the link (or
            // from the root for an absolute target), then the rest of the path.
            var rest = pending.ToArray();
            pending.Clear();
            if (Path.IsPathRooted(linkText))
            {
                current = Path.GetPathRoot(linkText) ?? root;
                linkText = linkText[current.Length..];
            }

            foreach (var part in linkText.Split(separators, StringSplitOptions.RemoveEmptyEntries))
            {
                pending.Enqueue(part);
            }

            foreach (var part in rest)
            {
                pending.Enqueue(part);
            }
        }

        return current;
    }

    private static bool EscapesMountViaReparsePoint(string mountRoot, string candidate)
    {
        var rootTrimmed = Path.TrimEndingDirectorySeparator(mountRoot);
        if (string.Equals(candidate, rootTrimmed, HostFsPath.Comparison))
        {
            return false;
        }

        // Callers pass full paths; one already under the root needs no renormalization.
        var underRoot = candidate.Length > rootTrimmed.Length + 1 &&
            candidate.StartsWith(rootTrimmed, HostFsPath.Comparison) &&
            candidate[rootTrimmed.Length] == Path.DirectorySeparatorChar;
        var relative = underRoot
            ? candidate.AsSpan(rootTrimmed.Length + 1)
            : Path.GetRelativePath(rootTrimmed, candidate).AsSpan();
        // A leading ".." segment means the candidate is not under the root. Match
        // the segment precisely: bare ".." or a "../" prefix, NOT a legitimate
        // file merely named "..foo". This branch is a defensive fallback (lexical
        // containment already passed before it runs), so it fails closed.
        if (relative is "." or ".." || Path.IsPathRooted(relative) ||
            (relative.Length > 2 && relative.StartsWith("..", StringComparison.Ordinal) &&
             (relative[2] == Path.DirectorySeparatorChar || relative[2] == Path.AltDirectorySeparatorChar)))
        {
            // Not actually under the root (should have been caught lexically);
            // treat as an escape rather than walk outside it.
            return true;
        }

        // Each component's key is the root joined with the segments so far. When
        // the relative part is a plain run of single-separated segments those keys
        // are exactly the candidate's own prefixes, so an already-verified
        // component is looked up as a slice of the candidate instead of a newly
        // built string. A resource scan resolves ~250k asset paths whose
        // directories were verified by the first file in each, and building every
        // prefix of every path was most of the 4 KB each resolution allocated.
        ReadOnlySpan<char> doubleSeparator = [Path.DirectorySeparatorChar, Path.DirectorySeparatorChar];
        var keysAreCandidatePrefixes = underRoot &&
            relative.Length > 0 &&
            relative[0] != Path.DirectorySeparatorChar &&
            relative.IndexOf(doubleSeparator) < 0;
        var verified = _verifiedMountComponents.GetAlternateLookup<ReadOnlySpan<char>>();
        var current = rootTrimmed;
        var offset = 0;
        while (offset < relative.Length)
        {
            var segmentStart = offset;
            var separator = relative[offset..].IndexOf(Path.DirectorySeparatorChar);
            var segmentLength = separator < 0 ? relative.Length - offset : separator;
            offset += segmentLength + 1;
            if (segmentLength == 0)
            {
                continue;
            }

            var segment = relative.Slice(segmentStart, segmentLength);
            // A component past NAME_MAX cannot name a host file at all. The
            // per-component stat used to surface that as ENAMETOOLONG, which
            // this guard treated as an unverifiable component and denied; a
            // directory listing instead reports the name as simply absent, so
            // the limit has to be checked here to keep failing closed.
            if (segment.Length > MaxHostPathComponentLength)
            {
                return true;
            }

            if (keysAreCandidatePrefixes)
            {
                var prefix = candidate.AsSpan(0, rootTrimmed.Length + 1 + segmentStart + segmentLength);
                if (verified.ContainsKey(prefix))
                {
                    continue;
                }

                current = prefix.Length == candidate.Length ? candidate : prefix.ToString();
            }
            else
            {
                current = Path.Combine(current, segment.ToString());
                if (_verifiedMountComponents.ContainsKey(current))
                {
                    continue;
                }
            }

            // One listing of the component's parent answers this question for
            // every sibling, which is what makes resolving a 223k-file image
            // affordable: a cold random lstat on the game volume costs ~180 us
            // against ~37 us per entry listed in directory order, and the
            // listing is paid once per directory instead of once per asset.
            var indexed = HostDirectoryIndex.Describe(current);
            switch (indexed.Verdict)
            {
                case HostDirectoryIndex.Verdict.Absent:
                    // Component does not exist yet (create path); nothing to follow.
                    return false;
                case HostDirectoryIndex.Verdict.Symlink:
                    // A link whose target stays inside the mount is an ordinary
                    // guest symlink (stat follows it, lstat describes it). One
                    // that leaves the mount is an escape. Not cached: the answer
                    // depends on the target, not just on this component.
                    if (!SymlinkStaysInsideMount(rootTrimmed, current))
                    {
                        return true;
                    }

                    continue;
                case HostDirectoryIndex.Verdict.File:
                    _aprFileSizeCache.TryAdd(
                        current,
                        indexed.Length < 0 ? 0UL : unchecked((ulong)indexed.Length));
                    _verifiedMountComponents.TryAdd(current, 0);
                    continue;
                case HostDirectoryIndex.Verdict.Directory:
                    _verifiedMountComponents.TryAdd(current, 0);
                    continue;
            }

            try
            {
                // One lstat answers both questions a resolved asset path asks: whether the
                // component is a link, and (for the file itself) its size for APR resolution.
                var component = new FileInfo(current);
                var attributes = component.Attributes;
                if ((int)attributes == -1)
                {
                    // Component does not exist yet (create path); nothing to follow.
                    break;
                }

                if ((attributes & FileAttributes.ReparsePoint) != 0)
                {
                    if (!SymlinkStaysInsideMount(rootTrimmed, current))
                    {
                        return true;
                    }

                    continue;
                }

                if ((attributes & FileAttributes.Directory) == 0)
                {
                    _aprFileSizeCache.TryAdd(current, component.Length < 0 ? 0UL : unchecked((ulong)component.Length));
                }

                _verifiedMountComponents.TryAdd(current, 0);
            }
            catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException)
            {
                // Component does not exist yet (create path); nothing to follow.
                break;
            }
            catch (Exception ex) when (
                ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                // The path comes from an untrusted dump, so a crafted over-long,
                // invalid-char, or unreadable intermediate component can make
                // GetAttributes throw. Fail closed: if containment cannot be
                // verified, treat it as an escape rather than let the exception
                // crash the syscall (ResolveGuestPath runs outside the callers'
                // try blocks).
                if (ex is UnauthorizedAccessException)
                {
                    SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(current);
                }

                return true;
            }
        }

        return false;
    }

    private static string ResolveDevlogAppRoot()
    {
        var configuredRoot = Environment.GetEnvironmentVariable("SHARPEMU_DEVLOG_APP_DIR");
        string root;
        if (!string.IsNullOrWhiteSpace(configuredRoot))
        {
            root = Path.GetFullPath(configuredRoot);
        }
        else
        {
            root = Path.Combine(ResolveGameLogRoot(), "devlog", "app");
        }

        Directory.CreateDirectory(root);
        return root;
    }

    internal static string ResolveTemp0Root()
    {
        const string temp0VariableName = "SHARPEMU_TEMP0_DIR";
        var configuredRoot = Environment.GetEnvironmentVariable(temp0VariableName);
        if (!string.IsNullOrWhiteSpace(configuredRoot))
        {
            return Path.GetFullPath(configuredRoot);
        }

        var app0Root = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
        var appName = string.IsNullOrWhiteSpace(app0Root)
            ? "default"
            : Path.GetFileName(Path.TrimEndingDirectorySeparator(app0Root));
        if (string.IsNullOrWhiteSpace(appName))
        {
            appName = "default";
        }

        var invalidChars = Path.GetInvalidFileNameChars();
        appName = new string(appName.Select(ch => invalidChars.Contains(ch) ? '_' : ch).ToArray());
        var root = Path.Combine(Path.GetTempPath(), "SharpEmu", "temp0", appName, Path.GetRandomFileName());
        Environment.SetEnvironmentVariable(temp0VariableName, root);
        return root;
    }

    private static string ResolveDownload0Root()
    {
        var cached = Volatile.Read(ref _cachedDownload0Root);
        if (!string.IsNullOrWhiteSpace(cached))
        {
            return cached;
        }

        const string download0VariableName = "SHARPEMU_DOWNLOAD0_DIR";
        var configuredRoot = Environment.GetEnvironmentVariable(download0VariableName);
        string root;
        if (!string.IsNullOrWhiteSpace(configuredRoot))
        {
            root = Path.GetFullPath(configuredRoot);
        }
        else
        {
            root = Path.Combine(GetPerAppWritableRoot(), "download0");
            Environment.SetEnvironmentVariable(download0VariableName, root);
        }

        Directory.CreateDirectory(root);
        Interlocked.CompareExchange(ref _cachedDownload0Root, root, null);
        return _cachedDownload0Root;
    }

    private static string ResolveHostRoot()
    {
        const string hostVariableName = "SHARPEMU_HOST_DIR";
        var configuredRoot = Environment.GetEnvironmentVariable(hostVariableName);
        string root;
        if (!string.IsNullOrWhiteSpace(configuredRoot))
        {
            root = Path.GetFullPath(configuredRoot);
        }
        else
        {
            root = Path.Combine(ResolveGameLogRoot(), "host");
        }

        Directory.CreateDirectory(root);
        return root;
    }

    private static string ResolveHostappRoot()
    {
        const string hostappVariableName = "SHARPEMU_HOSTAPP_DIR";
        var configuredRoot = Environment.GetEnvironmentVariable(hostappVariableName);
        string root;
        if (!string.IsNullOrWhiteSpace(configuredRoot))
        {
            root = Path.GetFullPath(configuredRoot);
        }
        else
        {
            root = Path.Combine(ResolveGameLogRoot(), "hostapp");
        }

        Directory.CreateDirectory(root);
        return root;
    }

    private static string ResolveGameLogRoot() =>
        Path.GetFullPath(SharpEmuPaths.LogsPath(
            "game_logs",
            Volatile.Read(ref _applicationTitleId)));

    private static string GetPerAppWritableRoot()
    {
        var app0Root = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
        var appName = string.IsNullOrWhiteSpace(app0Root)
            ? "default"
            : Path.GetFileName(Path.TrimEndingDirectorySeparator(app0Root));
        if (string.IsNullOrWhiteSpace(appName))
        {
            appName = "default";
        }

        var invalidChars = Path.GetInvalidFileNameChars();
        appName = new string(appName.Select(ch => invalidChars.Contains(ch) ? '_' : ch).ToArray());
        return SharpEmuPaths.UserPath("temp", appName);
    }

    private static void EnsureOpenParentDirectoryExists(string guestPath, string hostPath, int flags)
    {
        if (string.IsNullOrWhiteSpace(hostPath))
        {
            return;
        }

        var shouldCreateParent =
            (flags & O_CREAT) != 0 ||
            guestPath.StartsWith("/devlog/app/", StringComparison.Ordinal) ||
            guestPath.StartsWith("devlog/app/", StringComparison.Ordinal);
        if (!shouldCreateParent)
        {
            return;
        }

        var parentDirectory = Path.GetDirectoryName(hostPath);
        if (!string.IsNullOrWhiteSpace(parentDirectory))
        {
            Directory.CreateDirectory(parentDirectory);
            // A directory that did not exist when its own parent was listed is
            // recorded there as absent, which would deny every later path
            // through it.
            HostDirectoryIndex.Invalidate(parentDirectory);
        }
    }

    private static bool IsMutatingOpen(int flags) =>
        (flags & (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC | O_APPEND)) != 0;

    // Dev-build dumps (unpackaged UE titles, etc.) may write their Saved/ tree under
    // /app0, which is read-only on retail hardware. Opt in via SHARPEMU_WRITABLE_APP0=1
    // to allow those writes so such dumps can boot; defaults off to keep retail semantics.
    private static readonly bool _writableApp0 =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_WRITABLE_APP0"), "1", StringComparison.Ordinal);

    internal static bool IsApp0Writable => _writableApp0;

    public static bool IsReadOnlyGuestMutationPath(string guestPath)
    {
        var normalized = NormalizeGuestStatCachePath(guestPath);
        if (normalized is null)
        {
            return false;
        }

        if (IsUnderReadOnlyGuestMount(normalized))
        {
            return true;
        }

        // A path that resolves onto a read-only root (an archive mount reached through a
        // writable alias, a read-only registered mount) is refused as well.
        if (!string.IsNullOrEmpty(ResolveGuestPath(guestPath, out var readOnly)) && readOnly)
        {
            return true;
        }

        if (_writableApp0)
        {
            return false;
        }

        return string.Equals(normalized, "/app0", StringComparison.Ordinal) ||
               normalized.StartsWith("/app0/", StringComparison.Ordinal);
    }

    private static bool IsUnderReadOnlyGuestMount(string normalizedGuestPath)
    {
        lock (_guestMountGate)
        {
            foreach (var mountPoint in _readOnlyGuestMounts)
            {
                if (string.Equals(normalizedGuestPath, mountPoint, StringComparison.Ordinal) ||
                    normalizedGuestPath.StartsWith(mountPoint + "/", StringComparison.Ordinal))
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool TryReadCString(CpuContext ctx, ulong address, ulong maxLength, out byte[] bytes)
    {
        return TryReadBytesUntilNull(ctx, address, maxLength, 1_048_576, out bytes);
    }

    private static bool TryReadBytesUntilNull(
        CpuContext ctx,
        ulong address,
        ulong maxLength,
        int hardLimit,
        out byte[] bytes)
    {
        bytes = Array.Empty<byte>();
        if (address == 0)
        {
            return false;
        }

        var limit = (int)Math.Min(maxLength, (ulong)Math.Max(0, hardLimit));
        if (limit == 0)
        {
            return true;
        }

        const int maxChunkSize = 4096;
        const int inlineChunkSize = 256;
        Span<byte> inlineChunk = stackalloc byte[inlineChunkSize];
        var firstPageRemaining = maxChunkSize - (int)(address & (maxChunkSize - 1));
        var firstReadLength = Math.Min(limit, Math.Min(inlineChunkSize, firstPageRemaining));
        var firstSpan = inlineChunk[..firstReadLength];
        ulong offset = 0;
        if (TryReadCompat(ctx, address, firstSpan))
        {
            var nulIndex = firstSpan.IndexOf((byte)0);
            if (nulIndex >= 0)
            {
                bytes = firstSpan[..nulIndex].ToArray();
                return true;
            }

            offset = unchecked((ulong)firstReadLength);
        }

        var chunk = GC.AllocateUninitializedArray<byte>(Math.Min(maxChunkSize, limit));
        var writer = new ArrayBufferWriter<byte>(Math.Min(limit, 256));
        if (offset != 0)
        {
            firstSpan.CopyTo(writer.GetSpan(firstReadLength));
            writer.Advance(firstReadLength);
        }

        Span<byte> one = stackalloc byte[1];
        while (offset < (ulong)limit)
        {
            var current = address + offset;
            if (current < address)
            {
                return false;
            }

            var pageRemaining = maxChunkSize - (int)(current & (maxChunkSize - 1));
            var remaining = (int)Math.Min((ulong)limit - offset, (ulong)Math.Min(chunk.Length, pageRemaining));
            var span = chunk.AsSpan(0, remaining);
            if (TryReadCompat(ctx, current, span))
            {
                var nulIndex = span.IndexOf((byte)0);
                var copyLength = nulIndex >= 0 ? nulIndex : remaining;
                if (copyLength > 0)
                {
                    span[..copyLength].CopyTo(writer.GetSpan(copyLength));
                    writer.Advance(copyLength);
                }

                if (nulIndex >= 0)
                {
                    bytes = writer.WrittenSpan.ToArray();
                    return true;
                }

                offset += (ulong)remaining;
                continue;
            }

            if (!TryReadCompat(ctx, current, one))
            {
                return false;
            }

            if (one[0] == 0)
            {
                bytes = writer.WrittenSpan.ToArray();
                return true;
            }

            one.CopyTo(writer.GetSpan(1));
            writer.Advance(1);
            offset++;
        }

        bytes = writer.WrittenSpan.ToArray();
        return true;
    }

    private static bool TryCompareStrings(CpuContext ctx, ulong left, ulong right, ulong limit, out int compare)
    {
        compare = 0;
        if (left == 0 || right == 0)
        {
            return false;
        }

        var max = limit == ulong.MaxValue ? 1_048_576UL : Math.Min(limit, 1_048_576UL);
        Span<byte> leftByte = stackalloc byte[1];
        Span<byte> rightByte = stackalloc byte[1];
        for (ulong i = 0; i < max; i++)
        {
            if (!TryReadCompat(ctx, left + i, leftByte) ||
                !TryReadCompat(ctx, right + i, rightByte))
            {
                return false;
            }

            compare = leftByte[0] - rightByte[0];
            if (compare != 0 || leftByte[0] == 0 || rightByte[0] == 0)
            {
                return true;
            }
        }

        compare = 0;
        return true;
    }

    private static bool TryReadWideCString(CpuContext ctx, ulong address, ulong maxLength, out ushort[] units)
    {
        return TryReadWideCStringCore(ctx, address, maxLength, out units, out _);
    }

    private static bool TryReadWideCStringBounded(CpuContext ctx, ulong address, ulong maxLength, out ushort[] units, out bool terminated)
    {
        return TryReadWideCStringCore(ctx, address, maxLength, out units, out terminated);
    }

    private static bool TryReadWideCStringCore(
        CpuContext ctx,
        ulong address,
        ulong maxLength,
        out ushort[] units,
        out bool terminated)
    {
        units = Array.Empty<ushort>();
        terminated = false;
        if (address == 0)
        {
            return false;
        }

        var limit = (int)Math.Min(maxLength, 1_048_576UL);
        var buffer = new List<ushort>(Math.Min(limit, 256));
        const int maxReadBytes = 4096;
        var readBuffer = GC.AllocateUninitializedArray<byte>(
            Math.Min(maxReadBytes, Math.Max(WideCharSize, limit * WideCharSize)));
        var index = 0;
        while (index < limit)
        {
            var unitAddress = address + ((ulong)index * WideCharSize);
            if (unitAddress < address)
            {
                return false;
            }

            var remainingBytes = (limit - index) * WideCharSize;
            var pageBytesRemaining = maxReadBytes -
                (int)(unitAddress & (maxReadBytes - 1));
            var readBytes = Math.Min(
                readBuffer.Length,
                Math.Min(pageBytesRemaining, remainingBytes));
            readBytes &= ~(WideCharSize - 1);
            if (readBytes == 0 ||
                !TryReadCompat(ctx, unitAddress, readBuffer.AsSpan(0, readBytes)))
            {
                return false;
            }

            for (var offset = 0; offset < readBytes; offset += WideCharSize)
            {
                var unit = BinaryPrimitives.ReadUInt16LittleEndian(
                    readBuffer.AsSpan(offset, WideCharSize));
                if (unit == 0)
                {
                    terminated = true;
                    units = buffer.ToArray();
                    return true;
                }

                buffer.Add(unit);
                index++;
            }
        }

        units = buffer.ToArray();
        return true;
    }

    private static bool TryCompareWideStrings(CpuContext ctx, ulong left, ulong right, ulong limit, out int compare)
    {
        compare = 0;
        if (left == 0 || right == 0)
        {
            return false;
        }

        var max = limit == ulong.MaxValue ? 1_048_576UL : Math.Min(limit, 1_048_576UL);
        for (ulong i = 0; i < max; i++)
        {
            if (!TryReadUInt16Compat(ctx, left + (i * WideCharSize), out var leftUnit) ||
                !TryReadUInt16Compat(ctx, right + (i * WideCharSize), out var rightUnit))
            {
                return false;
            }

            compare = leftUnit == rightUnit ? 0 : leftUnit < rightUnit ? -1 : 1;
            if (compare != 0 || leftUnit == 0 || rightUnit == 0)
            {
                return true;
            }
        }

        compare = 0;
        return true;
    }

    private static byte[] EncodeWideUnits(ReadOnlySpan<ushort> units)
    {
        var bytes = new byte[units.Length * WideCharSize];
        for (var i = 0; i < units.Length; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(
                bytes.AsSpan(i * WideCharSize, WideCharSize),
                units[i]);
        }

        return bytes;
    }

    private static string DecodeWideUnits(ReadOnlySpan<ushort> units)
    {
        if (units.IsEmpty)
        {
            return string.Empty;
        }

        return new string(MemoryMarshal.Cast<ushort, char>(units));
    }

    private static bool TryConvertWideScalarToString(ushort scalar, out string text)
    {
        text = ((char)scalar).ToString();
        return true;
    }

    private static byte[] EncodeWideUnitsWithTerminator(ReadOnlySpan<ushort> units)
    {
        var bytes = new byte[(units.Length + 1) * WideCharSize];
        EncodeWideUnits(units).CopyTo(bytes, 0);
        return bytes;
    }

    private static bool TryWriteWideTerminator(CpuContext ctx, ulong address)
    {
        Span<byte> terminator = stackalloc byte[WideCharSize];
        terminator.Clear();
        return TryWriteCompat(ctx, address, terminator);
    }

    private static bool TryZeroWideDestination(CpuContext ctx, ulong destination, ulong destinationCount)
    {
        return destination == 0 || destinationCount == 0 || TryWriteWideTerminator(ctx, destination);
    }

    public static bool TryReadNullTerminatedUtf8(CpuContext ctx, ulong address, int maxLength, out string value)
    {
        var read = TryReadNullTerminatedBytes(ctx, address, maxLength, out var bytes);
        value = read ? Encoding.UTF8.GetString(bytes) : string.Empty;
        return read;
    }

    internal static bool TryReadNullTerminatedBytes(CpuContext ctx, ulong address, int maxLength, out byte[] bytes)
    {
        bytes = [];
        return address != 0 && maxLength > 0 &&
            TryReadBytesUntilNull(ctx, address, (ulong)maxLength, maxLength, out bytes);
    }

    private static bool TryResolveAprFilepath(CpuContext ctx, ulong pathListAddress, ulong index, out string guestPath)
    {
        var profile = FileIoProfile.Begin();
        var found = TryResolveAprFilepathCore(ctx, pathListAddress, index, out guestPath);
        FileIoProfile.End(FileIoProfile.Op.AprReadPath, profile, failed: !found);
        return found;
    }

    private static bool TryResolveAprFilepathCore(CpuContext ctx, ulong pathListAddress, ulong index, out string guestPath)
    {
        guestPath = string.Empty;
        if (TryReadAprPathPointer(ctx, pathListAddress + (index * sizeof(ulong)), out guestPath))
        {
            return true;
        }

        if (index != 0)
        {
            return false;
        }

        if (TryReadAprPathText(ctx, pathListAddress, out guestPath))
        {
            return true;
        }

        const ulong scanLimit = 0x40;
        for (ulong offset = 0; offset < scanLimit; offset += sizeof(ulong))
        {
            if (TryReadAprPathPointer(ctx, pathListAddress + offset, out guestPath))
            {
                return true;
            }
        }

        return false;
    }

    private static bool TryReadAprPathPointer(CpuContext ctx, ulong pointerAddress, out string guestPath)
    {
        guestPath = string.Empty;
        if (!ctx.TryReadUInt64(pointerAddress, out var candidatePath) || candidatePath == 0)
        {
            return false;
        }

        return TryReadAprPathText(ctx, candidatePath, out guestPath);
    }

    private static bool TryReadAprPathText(CpuContext ctx, ulong address, out string guestPath)
    {
        guestPath = string.Empty;
        if (TryReadNullTerminatedUtf8(ctx, address, MaxGuestStringLength, out guestPath) &&
            !string.IsNullOrWhiteSpace(guestPath))
        {
            return true;
        }

        if (!TryReadWideCString(ctx, address, MaxGuestStringLength, out var wideUnits))
        {
            return false;
        }

        guestPath = DecodeWideUnits(wideUnits);
        return !string.IsNullOrWhiteSpace(guestPath);
    }

    internal static bool TryReadCompat(CpuContext ctx, ulong address, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        if (ctx.Memory.TryRead(address, destination))
        {
            return true;
        }

        // Libc heap allocations are checked from the allocation table first: the host
        // page query only knows emulator mappings on Linux and macOS.
        if (!TryReadTrackedLibcHeap(address, destination) &&
            !TryReadHostMemory(address, destination))
        {
            return false;
        }

        var recoveryIndex = Interlocked.Increment(ref _hostMemoryReadFallbackCount);
        if (recoveryIndex <= 8)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARNING] host-read fallback#{recoveryIndex}: addr=0x{address:X16} len=0x{destination.Length:X}");
        }

        return true;
    }

    private static bool TryReadUInt32Compat(CpuContext ctx, ulong address, out uint value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        if (!TryReadCompat(ctx, address, bytes))
        {
            value = 0;
            return false;
        }

        value = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        return true;
    }

    private static bool TryReadUInt16Compat(CpuContext ctx, ulong address, out ushort value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(ushort)];
        if (!TryReadCompat(ctx, address, bytes))
        {
            value = 0;
            return false;
        }

        value = BinaryPrimitives.ReadUInt16LittleEndian(bytes);
        return true;
    }

    internal static bool TryReadUInt64Compat(CpuContext ctx, ulong address, out ulong value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        if (!TryReadCompat(ctx, address, bytes))
        {
            value = 0;
            return false;
        }

        value = BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        return true;
    }

    private static bool TryWriteCompat(CpuContext ctx, ulong address, ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty)
        {
            return true;
        }

        if (ctx.Memory.TryWrite(address, source))
        {
            return true;
        }

        if (!TryWriteTrackedLibcHeap(address, source) &&
            !TryWriteHostMemory(address, source))
        {
            return false;
        }

        var recoveryIndex = Interlocked.Increment(ref _hostMemoryWriteFallbackCount);
        if (recoveryIndex <= 8)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARNING] host-write fallback#{recoveryIndex}: addr=0x{address:X16} len=0x{source.Length:X}");
        }

        return true;
    }

    private static bool TryWriteUInt32Compat(CpuContext ctx, ulong address, uint value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        return TryWriteCompat(ctx, address, bytes);
    }

    internal static bool TryWriteUInt64Compat(CpuContext ctx, ulong address, ulong value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        return TryWriteCompat(ctx, address, bytes);
    }

    // One transaction for the whole batch: every entry would otherwise hand the GPU worker
    // its own mapping change and wait for the GPU to drain before it could run.
    private static int KernelBatchMapCore(CpuContext ctx, int flags)
    {
        if (!SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled)
            return RunBatchMap(ctx, flags);
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var changesBefore = _workerMappingChangesOnThread;
        var result = RunBatchMap(ctx, flags);
        NoteBatchMapStats(ctx, _workerMappingChangesOnThread == changesBefore, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        return result;
    }

    // A batch every entry of which runs on the guest thread is one direct transaction. Otherwise, with
    // BatchMapDirectLikeStandalone, a batch with one entry that needs the GPU worker (an unmap of GPU memory, a map
    // over it) runs each entry as its own call would, so only that entry parks the worker, for itself. Holding the
    // whole batch in one park kept the worker parked through every map entry as well: Demon's Souls streams with
    // batches of one unmap and two to four map_direct entries, 6-8 ms each, of which the unmap is ~1.3 ms. A batch
    // with more such entries (maps back into the GPU-registered window it unmaps) keeps one park for all of them,
    // which costs less than a park per entry. The count is judged on the state before the batch; a wrong guess only
    // costs time, since each entry still decides for itself. Entries ran one after another before too; the batch
    // was never atomic to the guest (a failing entry leaves the earlier ones).
    private static int RunBatchMap(CpuContext ctx, int flags)
    {
        if (!BatchMapDirectLikeStandalone || _insideMappingTransaction || GuestGpuMemoryHook.Current is null)
            return RunMappingTransaction(() => KernelBatchMapTransaction(ctx, flags), () => BatchOnlyAddsOutsideGpuMemory(ctx, flags));
        if (Monitor.IsEntered(_memoryGate))
            throw new InvalidOperationException("Cannot start a mapping transaction while holding the mapping lock.");
        int needingWorker;
        lock (_memoryGate)
        {
            needingWorker = BatchEntriesNeedingWorker(ctx, flags);
            if (needingWorker == 0)
                return RunDirectMappingTransaction(() => KernelBatchMapTransaction(ctx, flags));
        }

        return needingWorker == 1
            ? KernelBatchMapTransaction(ctx, flags)
            : RunMappingTransaction(() => KernelBatchMapTransaction(ctx, flags), () => BatchOnlyAddsOutsideGpuMemory(ctx, flags));
    }

    private static long _batchMapsNoted;

    // SHARPEMU_TRANSPORT_STATS=1: what each batch carried; every 2000th call is printed whole.
    private static void NoteBatchMapStats(CpuContext ctx, bool direct, long ticks)
    {
        var entriesAddress = ctx[CpuRegister.Rdi];
        var entryCount = Math.Clamp(unchecked((int)ctx[CpuRegister.Rsi]), 0, 64);
        Span<int> operations = stackalloc int[entryCount];
        var detail = Interlocked.Increment(ref _batchMapsNoted) % 2000 == 1 ? new System.Text.StringBuilder() : null;
        for (var index = 0; index < entryCount; index++)
        {
            var entryAddress = entriesAddress + (ulong)(index * OrbisKernelBatchMapEntrySize);
            operations[index] = TryReadBatchMapEntry(ctx, entryAddress, out var entry) ? entry.Operation : -1;
            detail?.Append(System.Globalization.CultureInfo.InvariantCulture,
                $" [{entry.Operation} 0x{entry.Start:X}+0x{entry.Length:X} off=0x{entry.Offset:X} prot={entry.Protection} type={entry.Type}]");
        }

        SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NoteBatchMap(operations, direct, ticks);
        if (detail is not null)
            Console.Error.WriteLine(
                $"[TRANSPORT][BATCHMAP] call {_batchMapsNoted}: entries={unchecked((int)ctx[CpuRegister.Rsi])} direct={direct} " +
                $"us={ticks * 1e6 / System.Diagnostics.Stopwatch.Frequency:F0}{detail}");
    }

    /// <summary>
    /// SHARPEMU_BATCH_MAP_DIRECT=0 restores the old batch: it runs on the guest thread only when every entry maps
    /// memory where the GPU has never looked, and otherwise the whole batch runs inside one GPU worker park (in the
    /// split a park and two calls), protect and map entries included, though the same calls made one by one park the
    /// worker only for an unmap or map of GPU memory (<see cref="RunBatchMap"/>).
    /// </summary>
    internal static readonly bool BatchMapDirectLikeStandalone =
        Environment.GetEnvironmentVariable("SHARPEMU_BATCH_MAP_DIRECT") != "0";

    // Every entry is one its standalone call would run on the guest thread: a map where the GPU has never looked
    // (sceKernelMapDirectMemory / sceKernelMapFlexibleMemory), a protection change (sceKernelMprotect and
    // sceKernelMtypeprotect never go through the GPU worker: the GPU side keeps its own view read-write and the page
    // guard folds the new protection in), or an unmap no GPU-registered span or lazy range reaches (sceKernelMunmap).
    private static bool BatchOnlyAddsOutsideGpuMemory(CpuContext ctx, int flags) => BatchEntriesNeedingWorker(ctx, flags) == 0;

    // How many entries their standalone call would run through the GPU worker; int.MaxValue for a batch that cannot
    // be read (its transaction reports the error).
    private static int BatchEntriesNeedingWorker(CpuContext ctx, int flags)
    {
        var entriesAddress = ctx[CpuRegister.Rdi];
        var entryCount = unchecked((int)ctx[CpuRegister.Rsi]);
        if (entryCount <= 0 || entryCount > 4096)
            return int.MaxValue;
        var needingWorker = 0;
        for (var index = 0; index < entryCount; index++)
        {
            var entryAddress = entriesAddress + (ulong)(index * OrbisKernelBatchMapEntrySize);
            if (!TryReadBatchMapEntry(ctx, entryAddress, out var entry))
                return int.MaxValue;
            var standaloneDirect = entry.Operation switch
            {
                OrbisKernelMapOpMapDirect or OrbisKernelMapOpMapFlexible =>
                    IsNewMappingOutsideGpuMemory(ctx, entryAddress + OrbisKernelBatchMapEntryStartOffset, entry.Length, unchecked((uint)flags)),
                OrbisKernelMapOpProtect or OrbisKernelMapOpTypeProtect => BatchMapDirectLikeStandalone,
                OrbisKernelMapOpUnmap => BatchMapDirectLikeStandalone &&
                    TryGetUnmapRange(entry.Start, entry.Length, out var unmapStart, out var unmapLength) &&
                    IsUnmapOutsideGpuMemory(unmapStart, unmapLength),
                _ => false,
            };
            if (!standaloneDirect)
                needingWorker++;
        }

        return needingWorker;
    }

    private static int KernelBatchMapTransaction(CpuContext ctx, int flags)
    {
        var entriesAddress = ctx[CpuRegister.Rdi];
        var entryCount = unchecked((int)ctx[CpuRegister.Rsi]);
        var processedOutAddress = ctx[CpuRegister.Rdx];
        var processedCount = 0;
        var result = (int)OrbisGen2Result.ORBIS_GEN2_OK;
        List<CarvedRun> carved = [];
        if (entryCount < 0 || (entriesAddress == 0 && entryCount != 0))
            result = MemoryInvalidArgument;
        else
            carved = CarveBatchMapRuns(ctx, flags, entriesAddress, entryCount);

        for (var index = 0; result == 0 && index < entryCount; index++)
        {
            var entryAddress = entriesAddress + (ulong)(index * OrbisKernelBatchMapEntrySize);
            if (!TryReadBatchMapEntry(ctx, entryAddress, out var entry) ||
                entry.Length == 0 ||
                entry.Operation < OrbisKernelMapOpMapDirect ||
                entry.Operation > OrbisKernelMapOpTypeProtect)
            {
                result = NoteMemoryCall(ctx, "sceKernelBatchMap", 4,
                    (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT, entry.Start);
                break;
            }

            var entryStarted = SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            if (entry.Operation == OrbisKernelMapOpMapDirect &&
                TryMapDirectGroup(ctx, flags, entriesAddress, index, entryCount, out var grouped))
            {
                // A group counts as one map entry in the phase times: it costs one host view.
                if (entryStarted != 0)
                    SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NotePhase(
                        SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.MappingPhase.MapDirectEntry,
                        System.Diagnostics.Stopwatch.GetTimestamp() - entryStarted);
                index += grouped - 1;
                processedCount += grouped;
                continue;
            }

            result = entry.Operation switch
            {
                OrbisKernelMapOpMapDirect => InvokeKernelMemoryOperation(
                    ctx,
                    KernelMapDirectMemory,
                    entryAddress + OrbisKernelBatchMapEntryStartOffset,
                    entry.Length,
                    entry.Protection,
                    unchecked((ulong)(uint)flags),
                    entry.Offset,
                    0),
                OrbisKernelMapOpUnmap => InvokeKernelMemoryOperation(
                    ctx,
                    KernelMunmap,
                    entry.Start,
                    entry.Length),
                OrbisKernelMapOpProtect => InvokeKernelMemoryOperation(
                    ctx,
                    KernelMprotect,
                    entry.Start,
                    entry.Length,
                    entry.Protection),
                OrbisKernelMapOpMapFlexible => InvokeKernelMemoryOperation(
                    ctx,
                    KernelMapNamedFlexibleMemory,
                    entryAddress + OrbisKernelBatchMapEntryStartOffset,
                    entry.Length,
                    entry.Protection,
                    unchecked((ulong)(uint)flags)),
                OrbisKernelMapOpTypeProtect => InvokeKernelMemoryOperation(
                    ctx,
                    KernelMtypeprotect,
                    entry.Start,
                    entry.Length,
                    entry.Type,
                    entry.Protection),
                _ => (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT,
            };
            if (entryStarted != 0 && entry.Operation is OrbisKernelMapOpMapDirect or OrbisKernelMapOpUnmap)
                SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.NotePhase(
                    entry.Operation == OrbisKernelMapOpUnmap
                        ? SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.MappingPhase.UnmapEntry
                        : SharpEmu.Libs.Gpu.GpuCommands.TransportPathStats.MappingPhase.MapDirectEntry,
                    System.Diagnostics.Stopwatch.GetTimestamp() - entryStarted);

            if (result != (int)OrbisGen2Result.ORBIS_GEN2_OK)
            {
                break;
            }

            processedCount++;
        }

        // The cut made up front removed the old mappings of entries the batch did not reach; they get them back.
        if (result != (int)OrbisGen2Result.ORBIS_GEN2_OK && carved.Count != 0)
        {
            lock (_memoryGate)
            {
                if (ResolveBackingSpace(ctx) is { } space)
                    RestoreCarvedRunsLocked(space, carved);
            }
        }

        if (processedOutAddress != 0 && !TryWriteInt32(ctx, processedOutAddress, processedCount))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        return result;
    }

    // Each host view costs one native map and, later, one native unmap, and with little free host memory each of those
    // waits on paging for a millisecond or more. A streaming batch maps runs of pages that sit next to each other in both
    // guest and direct memory, so consecutive fixed direct maps with the same protection that continue each other in both
    // are mapped as one host view. Every entry still gets its own mapping record, GPU note and write watch, as if mapped
    // alone; a later unmap of part of the run cuts the view like any partial unmap. Only when every entry of the run passes
    // the checks the entry would make, and the run is left to the per-entry path if the run's own checks or its map fail
    // before anything is recorded (with what the destination held put back), so a failing entry still stops the batch at
    // its own index. An entry over the batch's own table ends the run before it: the entries after it must be read from
    // what it maps there.
    private static bool TryMapDirectGroup(CpuContext ctx, int flags, ulong entriesAddress, int index, int entryCount,
        out int count)
    {
        count = 0;
        if (!CanMapBatchRuns(flags))
            return false;
        var tableEnd = entriesAddress + (ulong)entryCount * OrbisKernelBatchMapEntrySize;
        var group = new List<BatchMapEntry>();
        for (var next = index; next < entryCount; next++)
        {
            var entryAddress = entriesAddress + (ulong)(next * OrbisKernelBatchMapEntrySize);
            if (!TryReadBatchMapEntry(ctx, entryAddress, out var entry) || !IsPlainFixedDirectMap(entry) ||
                (entry.Start < tableEnd && entriesAddress < entry.Start + entry.Length) ||
                // The entry's address is written back as the entry alone would; a table that cannot take it stops the run.
                !ctx.TryWriteUInt64(entryAddress + OrbisKernelBatchMapEntryStartOffset, entry.Start))
                break;
            if (group.Count != 0)
            {
                var last = group[^1];
                if (entry.Start != last.Start + last.Length || entry.Offset != last.Offset + last.Length ||
                    entry.Protection != last.Protection)
                    break;
            }
            group.Add(entry);
        }

        if (group.Count < 2)
            return false;
        // RunBatchMap may run the entries outside a transaction, each deciding for itself whether it needs the GPU
        // worker. The run decides like one entry of its whole range; inside a batch's transaction it just runs.
        var start = group[0].Start;
        var length = group[^1].Start + group[^1].Length - start;
        var mapped = false;
        _ = RunMappingTransaction(() =>
        {
            mapped = TryMapDirectGroupCore(ctx, unchecked((uint)flags), group, length);
            return 0;
        }, () => IsUntouchedByGpu(start, length));
        if (mapped)
            count = group.Count;
        return mapped;
    }

    private static bool TryMapDirectGroupCore(CpuContext ctx, ulong flags, List<BatchMapEntry> group, ulong length)
    {
        var first = group[0];
        if (!TryDecodeMappedProtection(first.Protection, out var mode))
            return false;
        using var mapProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.KernelDirectMap);
        lock (_memoryGate)
        {
            // A failed selection keeps what was there.
            if (!HasPhysicalSpan(first.Offset, length) || ResolveBackingSpace(ctx) is not { } space ||
                !TrySelectReplacingBackingAddress(space, first.Start, length, OrbisPageSize, flags, out var address, out var replaced))
                return false;
            if (!space.TryMapBacked(address, length, first.Offset, mode, out _))
            {
                RestoreReplacedLocked(space, address, length, replaced);
                return false;
            }
            CommitReplacedLocked(replaced);
            foreach (var entry in group)
                RecordDirectMappingLocked(new MappedRegion(entry.Start, entry.Length, entry.Protection,
                    false, true, entry.Offset, entry.Offset, MemoryType: AllocatedMemoryTypeLocked(entry.Offset),
                    Traits: TraitsFromMapFlags(flags)), mode);
            if (ShouldTraceDirectMemory())
                Console.Error.WriteLine(
                    $"[LOADER][TRACE] map_direct applied address=0x{address:X} size=0x{length:X} offset=0x{first.Offset:X} " +
                    $"flags=0x{flags:X} entries={group.Count}");
            return true;
        }
    }

    // The flags of a batch whose direct maps replace what they cover and pass the flag checks of sceKernelMapDirectMemory.
    private static bool CanMapBatchRuns(int flags) =>
        (flags & OrbisKernelMapFixed) != 0 && (unchecked((uint)flags) & OrbisKernelMapNoOverwrite) == 0 &&
        TryResolveMapAlignment(unchecked((uint)flags), MapDirectAllowedFlags, 0, out _);

    // A direct map that passes every argument check MapDirectMemoryTransaction makes and lands where it asks. An entry in
    // the host's blocked window does not (GuestVaHole moves or refuses it): only its own call handles that.
    private static bool IsPlainFixedDirectMap(BatchMapEntry entry) =>
        entry.Operation == OrbisKernelMapOpMapDirect && IsValidMapRange(entry.Length, 0) &&
        entry.Start != 0 && IsAligned(entry.Start, OrbisPageSize) && entry.Start <= ulong.MaxValue - entry.Length &&
        (long)entry.Offset >= 0 && IsAligned(entry.Offset, OrbisPageSize) && entry.Offset <= ulong.MaxValue - entry.Length &&
        (entry.Protection & OrbisProtCpuExec) == 0 && TryDecodeMappedProtection(entry.Protection, out _) &&
        !(GuestVaHole.BlocksFixed && GuestVaHole.Overlaps(entry.Start, entry.Length)) &&
        GuestVaHole.TranslateRange(entry.Start, entry.Length) == entry.Start;

    // What CarveBatchMapRuns cut out of one run: the slices that were there, reservations included.
    private readonly record struct CarvedRun(ulong Address, ulong Length, MappedRegion[] Replaced);

    // A host view can only be unmapped whole, so a fixed map over part of a larger mapping unmaps all of it and maps the
    // rest again. A batch that maps pages one by one over a large mapping (a streaming pool) would pay that for every
    // entry, each time for the whole rest of the mapping. Each run of adjacent entries is cut out once here, and the
    // entries then map into reserved space. Only when every entry is a fixed direct map that will pass its checks and
    // none maps over the batch's own table. Returns what was cut out: a batch that fails puts it back where it did not
    // map (only runs whose old mappings are all direct are cut), so it leaves the mappings after the failed entry as they
    // were.
    private static List<CarvedRun> CarveBatchMapRuns(CpuContext ctx, int flags, ulong entriesAddress, int entryCount)
    {
        var carved = new List<CarvedRun>();
        // Cutting unmaps memory the GPU may hold, so it needs the batch's own transaction. A batch whose entries run on
        // their own (RunBatchMap) has at most one entry over mapped GPU memory, and cutting for one entry saves nothing.
        if (!CanMapBatchRuns(flags) || entryCount < 2 || entryCount > 4096 ||
            (!_insideMappingTransaction && GuestGpuMemoryHook.Current is not null))
            return carved;
        var tableEnd = entriesAddress + (ulong)entryCount * OrbisKernelBatchMapEntrySize;
        var entries = new BatchMapEntry[entryCount];
        for (var index = 0; index < entryCount; index++)
        {
            if (!TryReadBatchMapEntry(ctx, entriesAddress + (ulong)(index * OrbisKernelBatchMapEntrySize), out var entry) ||
                !IsPlainFixedDirectMap(entry) ||
                (entry.Start < tableEnd && entriesAddress < entry.Start + entry.Length))
                return carved;
            entries[index] = entry;
        }

        Array.Sort(entries, static (left, right) => left.Start.CompareTo(right.Start));
        lock (_memoryGate)
        {
            var space = ResolveBackingSpace(ctx);
            if (space is null)
                return carved;
            foreach (var entry in entries)
                if (!HasPhysicalSpan(entry.Offset, entry.Length))
                    return carved;
            for (var index = 0; index < entries.Length;)
            {
                var start = entries[index].Start;
                var end = start + entries[index].Length;
                var longest = entries[index].Length;
                while (++index < entries.Length && entries[index].Start <= end)
                {
                    end = Math.Max(end, entries[index].Start + entries[index].Length);
                    longest = Math.Max(longest, entries[index].Length);
                }

                // Mappings no longer than an entry are replaced whole by the entries, which costs nothing extra.
                if (!GetMappingSlices(start, end - start, clip: false).Any(region => !region.IsReserved && region.Length > longest))
                    continue;
                if (GetMappingSlices(start, end - start).Any(region => !region.IsReserved && !region.IsDirect))
                    continue;
                if (!TryReplaceWithHole(space, start, end - start, noOverwrite: false, out var replaced))
                    return carved;
                carved.Add(new CarvedRun(start, end - start, replaced));
            }
        }
        return carved;
    }

    // Puts back what CarveBatchMapRuns cut out wherever the batch did not map: direct mappings with their views,
    // reservations with their records (a memory pool's, a named one), and nothing where nothing was mapped.
    private static void RestoreCarvedRunsLocked(IGuestBackedSpace space, List<CarvedRun> carved)
    {
        foreach (var run in carved)
        {
            foreach (var hole in GetMappingSlices(run.Address, run.Length))
            {
                if (!hole.IsReserved)
                    continue;
                var holeEnd = hole.Address + hole.Length;
                RemoveMappingLocked(hole.Address, hole.Length);
                foreach (var region in run.Replaced)
                {
                    var start = Math.Max(region.Address, hole.Address);
                    var end = Math.Min(region.Address + region.Length, holeEnd);
                    if (start >= end)
                        continue;
                    var part = SliceMapping(region, start, end);
                    if (part.IsReserved)
                    {
                        ReplaceMappedRegionRangeLocked(part);
                        continue;
                    }
                    RestoreViews(space, [part]);
                    _ = TryDecodeMappedProtection(part.Protection, out var mode);
                    RecordDirectMappingLocked(part, mode);
                }
            }
        }
    }

    // A direct mapping's record and everything that follows from it, once its view stands.
    private static void RecordDirectMappingLocked(MappedRegion region, GuestPageProtection mode)
    {
        ReplaceMappedRegionRangeLocked(region);
        GuestGpuMemoryHook.NoteMapped(region.Address, region.Length, mode);
        // Direct memory the GPU may write gets its buffer owners when mapped, as AMM memory does
        // (AmprExports.MapAmmRunsLocked): a device-address store into a fresh page before any binding names it would
        // otherwise be dropped until the fault pass gives the page an owner.
        // AMM maps are covered by their caller (AmprExports.MapAmmRunsLocked).
        if ((region.Protection & OrbisProtGpuWrite) != 0 && !AmprExports.ContainsAmmRange(region.Address, region.Length))
            GuestGpuMemoryHook.Current?.EnsureGpuCoverage(region.Address, region.Length);
        GuestWriteWatch.OnDirectMapping(region.Address, region.Length, region.Protection);
        SharpEmu.HLE.GpuMemory.GuestSlotTrap.OnDirectMapping(region.Address, region.Length, region.Protection);
    }

    // A map that names no memory type gets the type the allocation was made with.
    private static int AllocatedMemoryTypeLocked(ulong directStart) =>
        TryFindDirectAllocationLocked(directStart, out var allocation) ? allocation.MemoryType : 0;

    internal static int InvokeKernelMemoryOperation(
        CpuContext ctx,
        Func<CpuContext, int> operation,
        ulong rdi = 0,
        ulong rsi = 0,
        ulong rdx = 0,
        ulong rcx = 0,
        ulong r8 = 0,
        ulong r9 = 0)
    {
        var savedRdi = ctx[CpuRegister.Rdi];
        var savedRsi = ctx[CpuRegister.Rsi];
        var savedRdx = ctx[CpuRegister.Rdx];
        var savedRcx = ctx[CpuRegister.Rcx];
        var savedR8 = ctx[CpuRegister.R8];
        var savedR9 = ctx[CpuRegister.R9];

        ctx[CpuRegister.Rdi] = rdi;
        ctx[CpuRegister.Rsi] = rsi;
        ctx[CpuRegister.Rdx] = rdx;
        ctx[CpuRegister.Rcx] = rcx;
        ctx[CpuRegister.R8] = r8;
        ctx[CpuRegister.R9] = r9;

        try
        {
            return operation(ctx);
        }
        finally
        {
            ctx[CpuRegister.Rdi] = savedRdi;
            ctx[CpuRegister.Rsi] = savedRsi;
            ctx[CpuRegister.Rdx] = savedRdx;
            ctx[CpuRegister.Rcx] = savedRcx;
            ctx[CpuRegister.R8] = savedR8;
            ctx[CpuRegister.R9] = savedR9;
        }
    }

    private static bool TryReadBatchMapEntry(CpuContext ctx, ulong entryAddress, out BatchMapEntry entry)
    {
        entry = default;
        if (!ctx.TryReadUInt64(entryAddress + OrbisKernelBatchMapEntryStartOffset, out var start) ||
            !ctx.TryReadUInt64(entryAddress + OrbisKernelBatchMapEntryOffsetOffset, out var offset) ||
            !ctx.TryReadUInt64(entryAddress + OrbisKernelBatchMapEntryLengthOffset, out var length))
        {
            return false;
        }

        Span<byte> protection = stackalloc byte[1];
        Span<byte> memoryType = stackalloc byte[1];
        if (!TryReadCompat(ctx, entryAddress + OrbisKernelBatchMapEntryProtectionOffset, protection) ||
            !TryReadCompat(ctx, entryAddress + OrbisKernelBatchMapEntryTypeOffset, memoryType) ||
            !TryReadUInt32Compat(ctx, entryAddress + OrbisKernelBatchMapEntryOperationOffset, out var operation))
        {
            return false;
        }

        entry = new BatchMapEntry(start, offset, length, protection[0], memoryType[0], unchecked((int)operation));
        return true;
    }

    // Protection and memory type are per mapping: a sub-range change splits the record and
    // leaves the physical allocation, and every other alias of it, untouched.
    private static bool TryApplyMappedRegionProtectionLocked(
        ulong address,
        ulong length,
        int protection,
        int? memoryType = null)
    {
        if (length == 0 || !TryAddU64(address, length, out _))
            return false;
        var slices = GetMappingSlices(address, length);
        if (!MappingsCoverRange(slices, address, length))
            return false;
        foreach (var slice in slices)
            ReplaceMappedRegionRangeLocked(slice with
            {
                Protection = protection,
                MemoryType = memoryType ?? slice.MemoryType,
            });
        return true;
    }

    /// <summary>
    /// Inserts <paramref name="replacement"/> into the tracked-region table,
    /// carving it out of any regions it overlaps and preserving the parts of
    /// those regions that fall outside it.
    /// </summary>
    /// <remarks>
    /// The table is a SortedList keyed by start address, so assigning directly
    /// destroys any existing entry that happens to share a start address. That
    /// silently discarded enclosing reservations: a title reserves a large range
    /// and then commits a small mapping at the same base, and the record of
    /// everything past the small mapping disappears — leaving sceKernelVirtualQuery
    /// unable to find memory the guest legitimately owns.
    ///
    /// Carving also keeps the table non-overlapping. Previously a new region
    /// starting inside an existing one produced two overlapping entries, which
    /// the ordered scan in TryFindVirtualQueryRegionLocked is not written to
    /// expect.
    /// </remarks>
    private static void ReplaceMappedRegionRangeLocked(MappedRegion replacement)
    {
        using var publicationProfile = GuestMemoryProfile.Measure(GuestMemoryProfile.Operation.MappingPublication);
        if (replacement.Length == 0 ||
            !TryAddU64(replacement.Address, replacement.Length, out var replacementEnd))
        {
            _mappedRegions[replacement.Address] = replacement;
            return;
        }

        var start = replacement.Address;
        if (_mappedRegions.TryGetValue(start, out var existing) && existing.Length == replacement.Length)
        {
            _mappedRegions[start] = replacement;
            return;
        }

        List<MappedRegion>? overlapping = null;
        foreach (var region in _mappedRegions.FromAddress(start))
        {
            if (region.Address >= replacementEnd)
                break;
            if (region.Length == 0 ||
                !TryAddU64(region.Address, region.Length, out var regionEnd))
            {
                continue;
            }

            if (region.Address < replacementEnd && regionEnd > start)
            {
                (overlapping ??= []).Add(region);
            }
        }

        if (overlapping is not null)
        {
            foreach (var region in overlapping)
            {
                _mappedRegions.Remove(region.Address);
            }

            foreach (var region in overlapping)
            {
                var regionEnd = region.Address + region.Length;
                if (region.Address < start)
                {
                    AddMappedRegionSliceLocked(region, region.Address, start, region.Protection);
                }

                if (regionEnd > replacementEnd)
                {
                    AddMappedRegionSliceLocked(region, replacementEnd, regionEnd, region.Protection);
                }
            }
        }

        _mappedRegions[start] = replacement;
    }

    private static void AddMappedRegionSliceLocked(
        MappedRegion source,
        ulong start,
        ulong end,
        int protection)
    {
        if (end <= start)
        {
            return;
        }

        var directStart = source.IsDirect
            ? unchecked(source.DirectStart + (start - source.Address))
            : 0UL;

        _mappedRegions[start] = source with
        {
            Address = start,
            Length = end - start,
            Protection = protection,
            DirectStart = directStart,
            BackingOffset = source.IsBacked
                ? source.BackingOffset + start - source.Address : 0,
        };
    }

    private static bool TryFindDirectAllocationLocked(ulong directStart, out DirectMemoryAllocationMap.Allocation allocation)
        => _directAllocations.TryFindAllocation(directStart, findNext: false, out allocation);

    private static bool TryNormalizeProtectRange(
        ulong address,
        ulong length,
        out ulong alignedAddress,
        out ulong alignedLength)
    {
        alignedAddress = 0;
        alignedLength = 0;
        if (length == 0 || !TryAddU64(address, length, out var endAddress))
        {
            return false;
        }

        alignedAddress = AlignDown(address, OrbisPageSize);
        var alignedEnd = AlignUp(endAddress, OrbisPageSize);
        alignedLength = alignedEnd - alignedAddress;
        return alignedLength != 0;
    }

    private static bool TryProtectHostRange(ulong address, ulong length, int orbisProtection)
    {
        if (length == 0 ||
            length > nuint.MaxValue ||
            !TryAddU64(address, length, out var endAddress))
        {
            return false;
        }

        var hostProtection = ResolveHostProtection(orbisProtection);
        var changes = new List<(nint Address, nuint Length, uint OldProtection)>();
        var cursor = address;
        var infoSize = (nuint)Marshal.SizeOf<MemoryBasicInformation>();
        while (cursor < endAddress)
        {
            if (VirtualQuery((nint)cursor, out var info, infoSize) == 0 ||
                info.State != MemCommit ||
                info.RegionSize == 0)
            {
                RestoreHostProtections(changes);
                return false;
            }

            var regionAddress = unchecked((ulong)info.BaseAddress);
            var regionLength = unchecked((ulong)info.RegionSize);
            if (cursor < regionAddress ||
                !TryAddU64(regionAddress, regionLength, out var regionEnd) ||
                regionEnd <= cursor)
            {
                RestoreHostProtections(changes);
                return false;
            }

            var segmentEnd = Math.Min(endAddress, regionEnd);
            var segmentLength = segmentEnd - cursor;
            if (!VirtualProtect(
                    (nint)cursor,
                    (nuint)segmentLength,
                    hostProtection,
                    out var oldProtection))
            {
                RestoreHostProtections(changes);
                return false;
            }

            changes.Add(((nint)cursor, (nuint)segmentLength, oldProtection));
            cursor = segmentEnd;
        }

        return true;
    }

    private static void RestoreHostProtections(
        List<(nint Address, nuint Length, uint OldProtection)> changes)
    {
        for (var index = changes.Count - 1; index >= 0; index--)
        {
            var change = changes[index];
            _ = VirtualProtect(
                change.Address,
                change.Length,
                change.OldProtection,
                out _);
        }
    }

    private static uint ResolveHostProtection(int orbisProtection)
    {
        var read = (orbisProtection & (OrbisProtCpuRead | OrbisProtGpuRead)) != 0;
        var write = (orbisProtection & (OrbisProtCpuWrite | OrbisProtGpuWrite)) != 0;
        var execute = (orbisProtection & OrbisProtCpuExec) != 0;

        if (execute)
        {
            return write
                ? HostPageExecuteReadWrite
                : read
                    ? HostPageExecuteRead
                    : HostPageExecute;
        }

        return write
            ? HostPageReadWrite
            : read
                ? HostPageReadOnly
                : HostPageNoAccess;
    }

    private static bool TryFindVirtualQueryRegionLocked(ulong queryAddress, bool findNext, out MappedRegion region)
    {
        region = default;
        if (_mappedRegions.TryFindAtOrBelow(queryAddress, out var candidate))
        {
            if (TryAddU64(candidate.Address, candidate.Length, out var candidateEnd) &&
                queryAddress >= candidate.Address &&
                queryAddress < candidateEnd)
            {
                region = candidate;
                return true;
            }
        }

        return findNext && _mappedRegions.TryFindAtOrAbove(queryAddress, out region);
    }

    private static void TraceDirectMemoryCall(
        CpuContext ctx,
        string operation,
        ulong length,
        ulong alignment,
        int memoryType,
        ulong outAddress,
        ulong selectedAddress = 0,
        OrbisGen2Result? result = null)
    {
        if (!ShouldTraceDirectMemory())
        {
            return;
        }

        var returnRip = 0UL;
        var stackPointer = ctx[CpuRegister.Rsp];
        if (stackPointer != 0)
        {
            _ = ctx.TryReadUInt64(stackPointer, out returnRip);
        }

        Console.Error.WriteLine(
            $"[LOADER][TRACE] {operation}: ret=0x{returnRip:X16} len=0x{length:X16} align=0x{alignment:X16} type=0x{memoryType:X8} out=0x{outAddress:X16} selected=0x{selectedAddress:X16} result={result?.ToString() ?? "<pending>"}");
    }

    // Cached once so the ~8 direct-memory call sites don't each do a
    // GetEnvironmentVariable P/Invoke per operation.
    private static readonly bool _traceDirectMemory = string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_LOG_DIRECT_MEMORY"), "1", StringComparison.Ordinal);

    private static bool ShouldTraceDirectMemory() => _traceDirectMemory;



    private static bool IsAligned(ulong value, ulong alignment) =>
        alignment != 0 && value % alignment == 0;

    private static bool TryAllocateDirectMemoryLocked(
        ulong searchStart,
        ulong searchEnd,
        ulong length,
        ulong alignment,
        int memoryType,
        ulong allocationLimit,
        out ulong selectedAddress)
        => _directAllocations.TryAllocate(searchStart, Math.Min(searchEnd, allocationLimit), length,
            alignment == 0 ? OrbisPageSize : alignment, memoryType, out selectedAddress);

    private static bool TryFindAvailableDirectMemorySpanLocked(
        ulong searchStart,
        ulong searchEnd,
        ulong alignment,
        out ulong spanStart,
        out ulong spanLength)
        => _directAllocations.TryFindAvailableRange(searchStart, searchEnd, alignment, out spanStart, out spanLength);

    private static unsafe bool TryReadHostMemory(ulong address, Span<byte> destination)
    {
        if (destination.IsEmpty || !IsHostRangeAccessible(address, (ulong)destination.Length, writeAccess: false))
        {
            return false;
        }

        try
        {
            foreach (var piece in GuestAddressWindow.Split(address, (ulong)destination.Length))
                new ReadOnlySpan<byte>((void*)piece.Host, (int)piece.Size).CopyTo(destination[(int)piece.OffsetFrom(address)..]);
            return true;
        }
        catch
        {
            return false;
        }
    }

    internal static bool TryReadTrackedLibcHeap(
        ulong address,
        Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        var length = (ulong)destination.Length;
        lock (_libcAllocGate)
        {
            foreach (var (allocationAddress, allocation) in _libcAllocations)
            {
                var allocationSize = (ulong)allocation.Size;
                var offset = address >= allocationAddress
                    ? address - allocationAddress
                    : ulong.MaxValue;
                if (offset > allocationSize ||
                    length > allocationSize - offset)
                {
                    continue;
                }

                // A live tracked allocation is valid host memory on every OS; the gate
                // keeps it from being freed during the copy.
                unsafe
                {
                    new ReadOnlySpan<byte>((void*)address, destination.Length).CopyTo(destination);
                }

                return true;
            }
        }

        return false;
    }

    internal static bool TryWriteTrackedLibcHeap(
        ulong address,
        ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty)
        {
            return true;
        }

        var length = (ulong)source.Length;
        lock (_libcAllocGate)
        {
            foreach (var (allocationAddress, allocation) in _libcAllocations)
            {
                var allocationSize = (ulong)allocation.Size;
                var offset = address >= allocationAddress
                    ? address - allocationAddress
                    : ulong.MaxValue;
                if (offset > allocationSize ||
                    length > allocationSize - offset)
                {
                    continue;
                }

                unsafe
                {
                    source.CopyTo(new Span<byte>((void*)address, source.Length));
                }

                return true;
            }
        }

        return false;
    }

    public static bool TryReadGuestStructure(CpuContext ctx, ulong address, Span<byte> destination) =>
        ctx.Memory.TryRead(address, destination) || TryReadShaderGuestMemory(address, destination);

    internal static bool TryReadShaderGuestMemory(
        ulong address,
        Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        if (TryReadTrackedLibcHeap(address, destination))
        {
            return true;
        }

        // Read with the mapping lock held: a kernel unmap cannot run between the
        // accessibility check and the copy, which would fault outside any catch.
        var length = (ulong)destination.Length;
        lock (_memoryGate)
        {
            if (TryFindVirtualQueryRegionLocked(address, findNext: false, out var region) &&
                length <= region.Length &&
                address >= region.Address &&
                length <= region.Address + region.Length - address)
            {
                return !region.IsReserved && TryReadHostMemory(address, destination);
            }

            // Direct execution uses guest virtual addresses as host virtual addresses. Some
            // native mmap paths predate _mappedRegions tracking, so untracked memory keeps the
            // committed/readable-page fallback, still under the lock.
            var slices = GetMappingSlices(address, length);
            return (slices.Length == 0 ||
                    (MappingsCoverRange(slices, address, length) && slices.All(slice => !slice.IsReserved))) &&
                TryReadHostMemory(address, destination);
        }
    }

    internal static bool TryReadTrackedLibcHeapGpuAlias(
        ulong packedAddress,
        Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        // Gen5 texture descriptors retain 46 bits of the byte address.  Host
        // libc allocations can live at 0x7F... on Linux, so recover the full
        // tracked allocation address when the descriptor contains its packed
        // low-bit alias.
        const ulong textureAddressMask = (1UL << 46) - 1;
        var length = (ulong)destination.Length;
        ulong resolvedAddress = 0;
        lock (_libcAllocGate)
        {
            foreach (var (allocationAddress, allocation) in _libcAllocations)
            {
                var packedBase = allocationAddress & textureAddressMask;
                if (packedAddress < packedBase)
                {
                    continue;
                }

                var offset = packedAddress - packedBase;
                var allocationSize = (ulong)allocation.Size;
                if (offset > allocationSize || length > allocationSize - offset)
                {
                    continue;
                }

                var candidate = allocationAddress + offset;
                if (resolvedAddress != 0 && resolvedAddress != candidate)
                {
                    // Do not guess if two live host allocations collide after
                    // descriptor address packing.
                    return false;
                }

                resolvedAddress = candidate;
            }

            return resolvedAddress != 0 &&
                   TryReadHostMemory(resolvedAddress, destination);
        }
    }

    private static bool TryAllocateLibcHeap(CpuContext? ctx, ulong requestedSize, nuint alignment, bool zeroFill, out ulong address)
    {
        address = 0;
        return TryConvertAllocationSize(requestedSize, out var size) &&
               TryAllocateLibcHeapCore(ctx, size, alignment, zeroFill, out address);
    }

    private static unsafe bool TryAllocateLibcHeapCore(CpuContext? ctx, nuint requestedSize, nuint alignment, bool zeroFill, out ulong address)
    {
        address = 0;
        alignment = NormalizeLibcAlignment(alignment);
        var actualSize = requestedSize == 0 ? 1u : requestedSize;

        if (ResolveLibcGuestHeap(ctx) is { } guestHeap &&
            TryAllocateGuestLibcHeap(guestHeap, ctx!, actualSize, alignment, zeroFill, out address))
        {
            return true;
        }

        nuint totalSize;
        try
        {
            checked
            {
                totalSize = actualSize + alignment - 1 + (nuint)IntPtr.Size;
            }
        }
        catch (OverflowException)
        {
            return false;
        }

        nint baseAddress;
        try
        {
            baseAddress = Marshal.AllocHGlobal(checked((nint)totalSize));
        }
        catch (OutOfMemoryException)
        {
            return false;
        }
        catch (OverflowException)
        {
            return false;
        }

        if (baseAddress == 0)
        {
            return false;
        }

        var alignedAddress = AlignUp(unchecked((ulong)baseAddress) + (ulong)IntPtr.Size, (ulong)alignment);
        lock (_libcAllocGate)
        {
            _libcAllocations[alignedAddress] = new LibcHeapAllocation(baseAddress, actualSize, alignment);
        }

        try
        {
            if (zeroFill)
            {
                NativeMemory.Clear((void*)alignedAddress, actualSize);
            }
        }
        catch
        {
            FreeLibcHeap(alignedAddress);
            return false;
        }

        address = alignedAddress;
        return true;
    }

    private static unsafe bool TryReallocateLibcHeap(CpuContext? ctx, ulong existingAddress, ulong requestedSize, out ulong resizedAddress)
    {
        resizedAddress = 0;
        if (existingAddress == 0)
        {
            return TryAllocateLibcHeap(ctx, requestedSize, DefaultLibcHeapAlignment, zeroFill: false, out resizedAddress);
        }

        if (requestedSize == 0)
        {
            FreeLibcHeap(existingAddress);
            return true;
        }

        LibcHeapAllocation allocation;
        lock (_libcAllocGate)
        {
            if (!_libcAllocations.TryGetValue(existingAddress, out allocation))
            {
                return false;
            }

            if (allocation.Kind != LibcHeapKind.HostHGlobal &&
                requestedSize <= allocation.Capacity)
            {
                _libcAllocations[existingAddress] = allocation with { Size = (nuint)requestedSize };
                resizedAddress = existingAddress;
                return true;
            }
        }

        if (!TryAllocateLibcHeap(ctx, requestedSize, allocation.Alignment, zeroFill: false, out resizedAddress))
        {
            return false;
        }

        var bytesToCopy = Math.Min(allocation.Size, (nuint)requestedSize);
        Buffer.MemoryCopy(
            source: (void*)existingAddress,
            destination: (void*)resizedAddress,
            destinationSizeInBytes: checked((long)Math.Max(bytesToCopy, 1u)),
            sourceBytesToCopy: checked((long)bytesToCopy));
        FreeLibcHeap(existingAddress);
        return true;
    }

    private static bool TryAllocateAlignedLibcHeap(CpuContext? ctx, ulong alignmentValue, ulong requestedSize, bool requireSizeMultiple, out ulong address)
    {
        address = 0;
        return TryValidateAlignedAllocation(
                   alignmentValue,
                   requestedSize,
                   requireSizeMultiple,
                   requirePointerSizedAlignment: false,
                   out var alignment,
                   out var size) &&
               TryAllocateLibcHeapCore(ctx, size, alignment, zeroFill: false, out address);
    }

    private static bool TryValidateAlignedAllocation(
        ulong alignmentValue,
        ulong requestedSize,
        bool requireSizeMultiple,
        bool requirePointerSizedAlignment,
        out nuint alignment,
        out nuint size)
    {
        alignment = 0;
        size = 0;
        if (!TryConvertAllocationSize(requestedSize, out size) ||
            alignmentValue == 0 ||
            alignmentValue > (ulong)nint.MaxValue)
        {
            return false;
        }

        alignment = (nuint)alignmentValue;
        if (!IsPowerOfTwo(alignment))
        {
            return false;
        }

        if (requirePointerSizedAlignment && alignment % (nuint)IntPtr.Size != 0)
        {
            return false;
        }

        if (alignment < (nuint)IntPtr.Size)
        {
            alignment = (nuint)IntPtr.Size;
        }

        if (requireSizeMultiple && size % alignment != 0)
        {
            return false;
        }

        return true;
    }

    private static void FreeLibcHeap(ulong address)
    {
        if (address == 0)
        {
            return;
        }

        LibcHeapAllocation allocation;
        lock (_libcAllocGate)
        {
            if (!_libcAllocations.Remove(address, out allocation))
            {
                return;
            }
        }

        if (allocation.Kind != LibcHeapKind.HostHGlobal)
        {
            FreeGuestLibcHeap(address, allocation);
            return;
        }

        Marshal.FreeHGlobal(allocation.BaseAddress);
    }

    private static bool TryMultiplyAllocationSize(ulong left, ulong right, out nuint size)
    {
        size = 0;
        if (!TryConvertAllocationSize(left, out var leftSize) ||
            !TryConvertAllocationSize(right, out var rightSize))
        {
            return false;
        }

        try
        {
            checked
            {
                size = leftSize * rightSize;
            }
        }
        catch (OverflowException)
        {
            return false;
        }

        return true;
    }

    private static bool TryConvertAllocationSize(ulong requestedSize, out nuint size)
    {
        size = 0;
        if (requestedSize > (ulong)nint.MaxValue)
        {
            return false;
        }

        size = (nuint)requestedSize;
        return true;
    }

    private static nuint NormalizeLibcAlignment(nuint alignment)
    {
        if (alignment < DefaultLibcHeapAlignment)
        {
            return DefaultLibcHeapAlignment;
        }

        return alignment;
    }

    private static bool IsPowerOfTwo(nuint value)
    {
        return value != 0 && (value & (value - 1)) == 0;
    }

    private static unsafe bool TryWriteHostMemory(ulong address, ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty || !IsHostRangeAccessible(address, (ulong)source.Length, writeAccess: true))
        {
            return false;
        }

        try
        {
            foreach (var piece in GuestAddressWindow.Split(address, (ulong)source.Length))
                source.Slice((int)piece.OffsetFrom(address), (int)piece.Size).CopyTo(new Span<byte>((void*)piece.Host, (int)piece.Size));
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static bool IsHostRangeAccessible(ulong address, ulong length, bool writeAccess)
    {
        if (address == 0 || length == 0)
        {
            return false;
        }

        const ulong canonicalUpper = 0x0000800000000000UL;
        if (address >= canonicalUpper)
        {
            return false;
        }

        if (ulong.MaxValue - address < length - 1)
        {
            return false;
        }

        var endAddress = address + length - 1;
        var currentAddress = address;
        while (currentAddress <= endAddress)
        {
            if (!TryQueryHostPage(currentAddress, out var info) ||
                !HasRequiredProtection(info.Protect, writeAccess))
            {
                return false;
            }

            var regionBase = unchecked((ulong)info.BaseAddress);
            var regionSize = (ulong)info.RegionSize;
            if (regionSize == 0 ||
                regionBase > currentAddress ||
                ulong.MaxValue - regionBase < regionSize)
            {
                return false;
            }

            var regionEnd = regionBase + regionSize;
            if (regionEnd <= currentAddress)
            {
                return false;
            }

            if (regionEnd > endAddress)
            {
                return true;
            }

            currentAddress = regionEnd;
        }

        return true;
    }

    private static bool TryQueryHostPage(ulong address, out MemoryBasicInformation info)
    {
        info = default;
        var size = (nuint)Marshal.SizeOf<MemoryBasicInformation>();
        if (VirtualQuery((nint)address, out info, size) == 0)
        {
            return false;
        }

        return info.State == MemCommit;
    }

    private static bool HasRequiredProtection(uint protect, bool writeAccess)
    {
        if ((protect & (HostPageNoAccess | HostPageGuard)) != 0)
        {
            return false;
        }

        const uint readableMask = HostPageReadOnly | HostPageReadWrite | HostPageWriteCopy | HostPageExecuteRead | HostPageExecuteReadWrite | HostPageExecuteWriteCopy;
        const uint writableMask = HostPageReadWrite | HostPageWriteCopy | HostPageExecuteReadWrite | HostPageExecuteWriteCopy;
        var expected = writeAccess ? writableMask : readableMask;
        return (protect & expected) != 0;
    }

    private static bool TryWriteInt32(CpuContext ctx, ulong address, int value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(int)];
        BitConverter.TryWriteBytes(bytes, value);
        return ctx.Memory.TryWrite(address, bytes);
    }

    private static bool TryWriteOpenDescriptorStat(CpuContext ctx, int fd, ulong statAddress)
    {
        if (fd is 0 or 1 or 2)
        {
            var now = DateTime.UtcNow;
            if (_logIo)
            {
                LogIoTrace("fstat", $"stdio:{fd}", $"fd={fd} size=0 dir=0");
            }
            // The console's stdio descriptors are the deci tty character devices.
            return TryWriteKernelStat(ctx, statAddress, KernelStatModeCharacterDevice, 0, now, now, now, $"stdio:{fd}");
        }

        string? hostPath = null;
        bool isDirectory = false;
        bool isRandomDevice = false;
        bool isPipe = false;
        lock (_fdGate)
        {
            if (_randomDeviceDescriptors.Contains(fd))
            {
                isRandomDevice = true;
            }
            else if (_openDirectories.TryGetValue(fd, out var directory))
            {
                hostPath = directory.Path;
                isDirectory = true;
            }
            else if (_openFiles.TryGetValue(fd, out var stream))
            {
                isPipe = stream is GuestPipeEndStream;
                hostPath = OpenFileName(stream);
            }
        }

        if (isPipe)
        {
            var now = DateTime.UtcNow;
            return TryWriteKernelStat(ctx, statAddress, KernelStatModeFifo, 0, now, now, now, $"pipe:{fd}");
        }

        if (isRandomDevice)
        {
            var now = DateTime.UtcNow;
            if (_logIo)
            {
                LogIoTrace("fstat", "/dev/urandom", $"fd={fd} size=0 device=random");
            }
            return TryWriteDeviceStat(ctx, statAddress, "/dev/urandom");
        }

        if (!string.IsNullOrWhiteSpace(hostPath))
        {
            long size = 0;
            if (!isDirectory)
            {
                try
                {
                    size = !File.Exists(hostPath) && App0Archive.TryGetFile(hostPath!, out var archivedSize)
                        ? (long)archivedSize
                        : new FileInfo(hostPath!).Length;
                }
                catch (IOException)
                {
                    size = -1;
                }
                catch (UnauthorizedAccessException)
                {
                    SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
                    size = -1;
                }
            }

            if (_logIo)
            {
                LogIoTrace("fstat", hostPath!, $"fd={fd} size={size} dir={(isDirectory ? 1 : 0)}");
            }
        }

        return !string.IsNullOrWhiteSpace(hostPath) && TryWriteHostPathStat(ctx, statAddress, hostPath!, isDirectory);
    }

    private static bool IsRandomDevicePath(string path) =>
        string.Equals(path, "/dev/random", StringComparison.Ordinal) ||
        string.Equals(path, "/dev/urandom", StringComparison.Ordinal);

    private static bool TryWriteHostPathStat(CpuContext ctx, ulong statAddress, string hostPath) =>
        StatHostPath(ctx, statAddress, hostPath, followLinks: true) == 0;

    /// <summary>
    /// stat(2)/lstat(2) of a host path: 0, or the errno. stat follows
    /// symlinks (a loop or over-deep chain is ELOOP, a dangling link ENOENT);
    /// lstat describes the link itself.
    /// </summary>
    private static int StatHostPath(CpuContext ctx, ulong statAddress, string hostPath, bool followLinks)
    {
        // The parent's listing already knows which of the two this is, so the
        // common case costs no syscall at all. Directory.Exists followed by
        // File.Exists is two stats before the five TryWriteHostPathStat needs.
        switch (HostDirectoryIndex.Describe(hostPath).Verdict)
        {
            case HostDirectoryIndex.Verdict.Directory:
                return StatResult(TryWriteHostPathStat(ctx, statAddress, hostPath, isDirectory: true));
            case HostDirectoryIndex.Verdict.File:
                return StatResult(TryWriteHostPathStat(ctx, statAddress, hostPath, isDirectory: false));
            case HostDirectoryIndex.Verdict.Symlink:
                return followLinks
                    ? StatSymlinkTarget(ctx, statAddress, hostPath)
                    : StatResult(TryWriteSymlinkStat(ctx, statAddress, hostPath));
            case HostDirectoryIndex.Verdict.Absent when TrustsIndexAbsence(hostPath):
                // The listing covers the game image only; a mod can add a name it lacks.
                return OverlaySuppliesAbsentPath(hostPath, out var overlayDirectory)
                    ? StatResult(TryWriteHostPathStat(ctx, statAddress, hostPath, overlayDirectory))
                    : OrbisErrno.ENOENT;
        }

        if (IsHostSymlink(hostPath))
        {
            return followLinks
                ? StatSymlinkTarget(ctx, statAddress, hostPath)
                : StatResult(TryWriteSymlinkStat(ctx, statAddress, hostPath));
        }

        var isDirectory = HostDirectoryExists(hostPath);
        if (!isDirectory && !HostFileExists(hostPath))
        {
            return MissingPathErrno(hostPath);
        }

        return StatResult(TryWriteHostPathStat(ctx, statAddress, hostPath, isDirectory));
    }

    private static int StatResult(bool written) => written ? 0 : OrbisErrno.ENOENT;

    // MAXSYMLINKS in FreeBSD sys/param.h.
    private const int MaxSymlinkDepth = 32;

    private static int StatSymlinkTarget(CpuContext ctx, ulong statAddress, string hostPath)
    {
        var current = hostPath;
        for (var depth = 0; depth < MaxSymlinkDepth; depth++)
        {
            FileSystemInfo? target;
            try
            {
                target = File.ResolveLinkTarget(current, returnFinalTarget: false);
            }
            catch (IOException)
            {
                return OrbisErrno.ELOOP;
            }
            catch (UnauthorizedAccessException)
            {
                return OrbisErrno.EACCES;
            }

            if (target is null)
            {
                break; // current is no longer a link
            }

            current = Path.IsPathRooted(target.ToString())
                ? target.FullName
                : Path.GetFullPath(target.ToString(), Path.GetDirectoryName(current) ?? "/");
            if (!IsHostSymlink(current))
            {
                var isDirectory = Directory.Exists(current);
                if (!isDirectory && !File.Exists(current))
                {
                    return OrbisErrno.ENOENT; // dangling link
                }

                // stat describes the target: its inode, mode and size.
                return StatResult(TryWriteHostPathStat(ctx, statAddress, current, isDirectory));
            }
        }

        return OrbisErrno.ELOOP;
    }

    private static bool IsHostSymlink(string hostPath)
    {
        try
        {
            var info = new FileInfo(hostPath);
            return info.LinkTarget is not null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return false;
        }
    }

    private static bool TryWriteSymlinkStat(CpuContext ctx, ulong statAddress, string hostPath)
    {
        try
        {
            var info = new FileInfo(hostPath);
            var target = info.LinkTarget ?? string.Empty;
            return TryWriteKernelStat(
                ctx,
                statAddress,
                KernelStatModeSymlink,
                Encoding.UTF8.GetByteCount(target),
                info.LastAccessTimeUtc,
                info.LastWriteTimeUtc,
                info.CreationTimeUtc,
                hostPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    // S_IFLNK | 0755.
    private const ushort KernelStatModeSymlink = 0xA1ED;

    /// <summary>
    /// Why a path is missing: ENOTDIR when a component on the way is a file,
    /// otherwise ENOENT.
    /// </summary>
    private static int MissingPathErrno(string hostPath)
    {
        try
        {
            var parent = Path.GetDirectoryName(hostPath);
            while (!string.IsNullOrEmpty(parent))
            {
                if (Directory.Exists(parent))
                {
                    return OrbisErrno.ENOENT;
                }

                if (File.Exists(parent))
                {
                    return OrbisErrno.ENOTDIR;
                }

                parent = Path.GetDirectoryName(parent);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
        {
        }

        return OrbisErrno.ENOENT;
    }

    /// <summary>
    /// ENAMETOOLONG for a guest path past PATH_MAX or with a component past
    /// NAME_MAX, else 0.
    /// </summary>
    internal static int GuestPathLengthErrno(string guestPath)
    {
        if (Encoding.UTF8.GetByteCount(guestPath) >= GuestPathMax)
        {
            return OrbisErrno.ENAMETOOLONG;
        }

        foreach (var component in guestPath.Split('/'))
        {
            if (Encoding.UTF8.GetByteCount(component) > GuestNameMax)
            {
                return OrbisErrno.ENAMETOOLONG;
            }
        }

        return 0;
    }

    // /app0 is the read-only game image, so a path that is not in it now will not
    // appear later. Remembering the absent ones turns a repeated pair of host stats
    // on the (slow, external) game volume into a dictionary probe; Demon's Souls
    // resolves tens of thousands of paths per boot and misses are the common case.
    private static readonly ConcurrentDictionary<string, byte> _aprMissingImagePaths = new(HostFsPath.Comparer);

    // A listing's "this name is absent" answer is authoritative only where
    // nothing creates files behind the kernel exports' back. /app0 is the
    // read-only game image, and it is also where the 223k paths that make the
    // index worth having live. Everywhere else (temp0, savedata, hostapp) the
    // emulator's own libc/save-data layers write files directly, so a stale
    // absence there would deny a file that exists: those paths fall back to a
    // fresh probe.
    // An app0 mounted from an archive keeps most of its files only in the archive, so a host
    // listing that lacks a name proves nothing there.
    private static bool TrustsIndexAbsence(string hostPath) =>
        !_writableApp0 && !App0Archive.IsMounted && IsUnderApp0(hostPath);

    /// <summary>
    /// Whether a mounted mod supplies an /app0 path the game image's listing
    /// lacks: a mod-only directory, or a mod-only file a caller has not yet
    /// mapped through <see cref="GameFileOverlay.ResolveFile"/>.
    /// </summary>
    /// <remarks>
    /// Asked only where an index absence would otherwise be final, so a name
    /// the image has costs nothing extra and, without a mod, this is a null check.
    /// </remarks>
    private static bool OverlaySuppliesAbsentPath(string hostPath, out bool isDirectory)
    {
        isDirectory = false;
        if (!GameFileOverlay.IsMounted)
        {
            return false;
        }

        if (GameFileOverlay.IsDirectory(hostPath))
        {
            isDirectory = true;
            return true;
        }

        return !ReferenceEquals(GameFileOverlay.ResolveFile(hostPath), hostPath);
    }

    /// <summary>
    /// The length of a read-only game-image file that path resolution has
    /// already measured, without asking the host again.
    /// </summary>
    /// <remarks>
    /// Opening an asset for AMPR streaming needs its length to bound the read.
    /// RandomAccess.GetLength is an fstat of an inode that resolving the very
    /// same path just stat'ed, which on the external game volume is a second
    /// cold metadata read; Demon's Souls pays it 10.6k times per boot. The
    /// answer is only served for the read-only /app0 image, where it cannot go
    /// stale under us - anywhere a guest or the emulator can write, the caller
    /// must measure the file itself.
    /// </remarks>
    internal static bool TryGetReadOnlyImageLength(string hostPath, out long length)
    {
        length = -1;
        if (string.IsNullOrEmpty(hostPath) || !TrustsIndexAbsence(hostPath))
        {
            return false;
        }

        // Resolution measured the image's file; a mod that replaces it serves
        // another length, which only the mod file itself can answer.
        if (GameFileOverlay.IsMounted && !ReferenceEquals(GameFileOverlay.ResolveFile(hostPath), hostPath))
        {
            return false;
        }

        if (_aprFileSizeCache.TryGetValue(hostPath, out var cached))
        {
            length = unchecked((long)cached);
            return length >= 0;
        }

        var indexed = HostDirectoryIndex.Describe(hostPath);
        if (indexed.Verdict != HostDirectoryIndex.Verdict.File || indexed.Length < 0)
        {
            return false;
        }

        length = indexed.Length;
        return true;
    }

    private static bool IsUnderApp0(string cachePath)
    {
        var app0Root = ResolveApp0Root();
        return !string.IsNullOrWhiteSpace(app0Root) &&
            cachePath.StartsWith(Path.TrimEndingDirectorySeparator(app0Root) + Path.DirectorySeparatorChar, HostFsPath.Comparison);
    }

    internal static bool TryGetAprFileSize(string hostPath, out ulong size)
    {
        var profile = FileIoProfile.Begin();
        var found = TryGetAprFileSizeCore(hostPath, out size);
        FileIoProfile.End(FileIoProfile.Op.AprFileSize, profile, failed: !found);
        return found;
    }

    private static bool TryGetAprFileSizeCore(string hostPath, out ulong size)
    {
        hostPath = GameFileOverlay.ResolveFile(hostPath);
        size = 0;

        string cachePath;
        try
        {
            cachePath = Path.GetFullPath(hostPath);
        }
        catch
        {
            cachePath = hostPath;
        }

        if (_aprFileSizeCache.TryGetValue(cachePath, out size))
        {
            return true;
        }

        if (_aprMissingImagePaths.ContainsKey(cachePath))
        {
            return false;
        }

        // An archive-mounted app0 has almost none of its files on disk, and the ones it has were
        // extracted from the archive, so the archive's answer is the disk's. Asking it first skips a
        // host directory listing and a stat that both miss for nearly every asset: Demon's Souls
        // sizes each of its ~250k files once while it loads.
        try
        {
            if (App0Archive.TryGetEntry(cachePath, out var archivedDirectory, out var archivedSize))
            {
                size = archivedDirectory ? 65536 : archivedSize;
                _aprFileSizeCache.TryAdd(cachePath, size);
                return true;
            }
        }
        catch
        {
            return false;
        }

        // The listing that verified containment also carries the length, so an
        // asset whose path was just resolved needs no stat of its own.
        var indexed = HostDirectoryIndex.Describe(cachePath);
        switch (indexed.Verdict)
        {
            case HostDirectoryIndex.Verdict.File:
                size = indexed.Length < 0 ? 0UL : unchecked((ulong)indexed.Length);
                _aprFileSizeCache.TryAdd(cachePath, size);
                return true;
            case HostDirectoryIndex.Verdict.Directory:
                size = 65536;
                _aprFileSizeCache.TryAdd(cachePath, size);
                return true;
            case HostDirectoryIndex.Verdict.Absent when TrustsIndexAbsence(cachePath):
                // The file was mapped through the overlay above; a mod-only
                // directory is the one name the image listing cannot know.
                if (GameFileOverlay.IsDirectory(cachePath))
                {
                    size = 65536;
                    _aprFileSizeCache.TryAdd(cachePath, size);
                    return true;
                }

                _aprMissingImagePaths.TryAdd(cachePath, 0);
                return false;
        }

        try
        {
            var fileInfo = new FileInfo(cachePath);
            if (fileInfo.Exists)
            {
                var length = fileInfo.Length;
                size = length < 0 ? 0UL : unchecked((ulong)length);
                _aprFileSizeCache.TryAdd(cachePath, size);
                return true;
            }

            if (!new DirectoryInfo(cachePath).Exists && !GameFileOverlay.IsDirectory(cachePath))
            {
                if (IsUnderApp0(cachePath))
                {
                    _aprMissingImagePaths.TryAdd(cachePath, 0);
                }

                return false;
            }

            size = 65536;
            _aprFileSizeCache.TryAdd(cachePath, size);
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(cachePath);
            return false;
        }
        catch
        {
            return false;
        }
    }

    private static bool TryWriteHostPathStat(CpuContext ctx, ulong statAddress, string hostPath, bool isDirectory)
    {
        hostPath = isDirectory ? GameFileOverlay.DirectorySource(hostPath) ?? hostPath : GameFileOverlay.ResolveFile(hostPath);
        var profile = FileIoProfile.Begin();
        var ok = TryWriteHostPathStatCore(ctx, statAddress, hostPath, isDirectory);
        FileIoProfile.End(FileIoProfile.Op.HostStat, profile, failed: !ok);
        return ok;
    }

    private static bool TryWriteHostPathStatCore(CpuContext ctx, ulong statAddress, string hostPath, bool isDirectory)
    {
        try
        {
            // One FileSystemInfo caches one stat, and every field below reads out
            // of it. Asking File.GetLastAccessTimeUtc/GetLastWriteTimeUtc/
            // GetCreationTimeUtc/FileInfo.Length separately — on top of the
            // Exists probe — cost five stats of the same inode, which on the
            // external game volume is five cold metadata reads.
            FileSystemInfo info = isDirectory
                ? new DirectoryInfo(hostPath)
                : new FileInfo(hostPath);
            if (!info.Exists)
            {
                return TryWriteArchivePathStat(ctx, statAddress, hostPath, isDirectory);
            }

            var size = isDirectory ? 65536L : ((FileInfo)info).Length;
            var creationTime = info.CreationTimeUtc;
            return TryWriteKernelStat(
                ctx,
                statAddress,
                GuestFileModes.Apply(hostPath, isDirectory ? KernelStatModeDirectory : KernelStatModeRegular, creationTime),
                size,
                info.LastAccessTimeUtc,
                info.LastWriteTimeUtc,
                creationTime,
                hostPath);
        }
        catch (UnauthorizedAccessException)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
            return false;
        }
        catch
        {
            return false;
        }
    }

    // A path under an app0 mounted from an archive that is not on disk takes its times from the archive.
    private static bool TryWriteArchivePathStat(CpuContext ctx, ulong statAddress, string hostPath, bool isDirectory)
    {
        if (!App0Archive.TryResolve(hostPath, out var archive, out var node) ||
            (isDirectory ? !archive.IsDirectory(node) : !archive.IsFile(node)))
        {
            return false;
        }

        var size = isDirectory
            ? 65536L
            : App0FileOverlay.TryGet(hostPath, out var overlay) && overlay.Content is { } content
                ? content.Length
                : (long)archive.GetFileSize(node);
        var archiveTime = InheritedFiles.GetStamp(archive.Path).LastWriteTimeUtc;
        return TryWriteKernelStat(
            ctx,
            statAddress,
            isDirectory ? KernelStatModeDirectory : KernelStatModeRegular,
            size,
            archiveTime,
            archiveTime,
            archiveTime,
            hostPath);
    }

    /// <summary>stat of a character device node such as /dev/urandom.</summary>
    private static bool TryWriteDeviceStat(CpuContext ctx, ulong statAddress, string guestPath)
    {
        var now = DateTime.UtcNow;
        return TryWriteKernelStat(ctx, statAddress, KernelStatModeCharacterDevice, 0, now, now, now, guestPath);
    }

    private static bool HostFileExists(string hostPath) =>
        File.Exists(hostPath) || App0Archive.TryGetFile(hostPath, out _);

    private static bool HostDirectoryExists(string hostPath) =>
        Directory.Exists(hostPath) || GameFileOverlay.IsDirectory(hostPath) || App0Archive.IsDirectory(hostPath);

    private static string OpenFileName(Stream stream) => stream switch
    {
        FileStream file => file.Name,
        ZArchiveFileStream archived => archived.Name,
        _ => string.Empty,
    };

    private static bool TryWriteKernelStat(
        CpuContext ctx,
        ulong statAddress,
        ushort mode,
        long size,
        DateTime lastAccessUtc,
        DateTime lastWriteUtc,
        DateTime creationUtc,
        string inodeSeed)
    {
        Span<byte> payload = stackalloc byte[KernelStatSize];
        payload.Clear();

        var isDirectory = (mode & 0xF000) == (KernelStatModeDirectory & 0xF000);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStDevOffset..], ComputeDeviceId(inodeSeed));
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStInoOffset..], ComputeInode(inodeSeed));
        BinaryPrimitives.WriteUInt16LittleEndian(payload[KernelStatStModeOffset..], mode);
        BinaryPrimitives.WriteUInt16LittleEndian(payload[KernelStatStNlinkOffset..], 1);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStUidOffset..], 0);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStGidOffset..], 0);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStRdevOffset..], 0);
        WriteKernelTimespec(payload[KernelStatStAtimOffset..], lastAccessUtc);
        WriteKernelTimespec(payload[KernelStatStMtimOffset..], lastWriteUtc);
        WriteKernelTimespec(payload[KernelStatStCtimOffset..], lastWriteUtc);
        BinaryPrimitives.WriteInt64LittleEndian(payload[KernelStatStSizeOffset..], size);
        BinaryPrimitives.WriteInt64LittleEndian(payload[KernelStatStBlocksOffset..], isDirectory ? 128 : (size + 511) / 512);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStBlksizeOffset..], isDirectory ? 65536U : 512U);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStFlagsOffset..], 0);
        BinaryPrimitives.WriteUInt32LittleEndian(payload[KernelStatStGenOffset..], 0);
        BinaryPrimitives.WriteInt32LittleEndian(payload[KernelStatStLspareOffset..], 0);
        WriteKernelTimespec(payload[KernelStatStBirthtimOffset..], creationUtc);
        return TryWriteCompat(ctx, statAddress, payload);
    }

    private static void WriteKernelTimespec(Span<byte> destination, DateTime utcTime)
    {
        var timestamp = utcTime.Kind == DateTimeKind.Utc ? utcTime : utcTime.ToUniversalTime();
        var dto = new DateTimeOffset(timestamp);
        BinaryPrimitives.WriteInt64LittleEndian(destination, dto.ToUnixTimeSeconds());
        var ticksWithinSecond = timestamp.Ticks % TimeSpan.TicksPerSecond;
        BinaryPrimitives.WriteInt64LittleEndian(destination[sizeof(long)..], ticksWithinSecond * 100);
    }

    private static int KernelGetdirentriesCore(CpuContext ctx, int fd, ulong bufferAddress, int requested, ulong basePointerAddress)
    {
        var profile = FileIoProfile.Begin();
        var outcome = KernelGetdirentriesCoreInner(ctx, fd, bufferAddress, requested, basePointerAddress);
        FileIoProfile.End(
            FileIoProfile.Op.Getdents,
            profile,
            failed: outcome != (int)OrbisGen2Result.ORBIS_GEN2_OK);
        return outcome;
    }

    private static int KernelGetdirentriesCoreInner(CpuContext ctx, int fd, ulong bufferAddress, int requested, ulong basePointerAddress)
    {
        if (fd < 0 || bufferAddress == 0 || requested < 12)
        {
            ctx[CpuRegister.Rax] = unchecked((ulong)(int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        OpenDirectory? directory;
        bool isOpenFile;
        lock (_fdGate)
        {
            _openDirectories.TryGetValue(fd, out directory);
            isOpenFile = directory is null && _openFiles.ContainsKey(fd);
        }

        if (directory is null)
        {
            // A regular file fd used with getdents must not look like EOF (rax=0);
            // that path has caused GTA's fiWriteAsyncDataWorker to treat the fd
            // integer as a pointer and AV at address 0xB1.
            var error = isOpenFile
                ? OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT
                : OrbisGen2Result.ORBIS_GEN2_ERROR_EBADF;
            if (_logIo)
            {
                LogIoTrace("getdents", $"fd:{fd}", $"result={(isOpenFile ? "not_directory" : "badfd")}");
            }
            ctx[CpuRegister.Rax] = unchecked((ulong)(int)error);
            return (int)error;
        }

        var currentIndex = directory.NextIndex;
        if (basePointerAddress != 0 && !TryWriteUInt64Compat(ctx, basePointerAddress, (ulong)currentIndex))
        {
            ctx[CpuRegister.Rax] = unchecked((ulong)(int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (currentIndex >= directory.Entries.Length)
        {
            if (_logIo)
            {
                LogIoTrace("getdents", directory.Path, $"fd={fd} result=eof entries={directory.Entries.Length}");
            }
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var payload = new byte[Math.Min(requested, 65536)];
        var written = 0;
        while (currentIndex < directory.Entries.Length)
        {
            var entryName = directory.Entries[currentIndex];
            var entryBytes = Encoding.UTF8.GetBytes(entryName);
            var nameLength = Math.Min(entryBytes.Length, 255);
            var recordLength = (8 + nameLength + 1 + 3) & ~3;
            if (recordLength > payload.Length - written)
            {
                if (written == 0)
                {
                    return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
                }

                break;
            }

            var record = payload.AsSpan(written, recordLength);
            var entryHostPath = entryName switch
            {
                "." => directory.Path,
                ".." => Path.GetDirectoryName(directory.Path.TrimEnd('/', '\\')) ?? directory.Path,
                _ => Path.Combine(directory.Path, entryName),
            };
            // The same inode stat reports for this name (never 0: libc readdir
            // skips d_fileno 0 entries as deleted).
            BinaryPrimitives.WriteUInt32LittleEndian(record, ComputeInode(entryHostPath));
            BinaryPrimitives.WriteUInt16LittleEndian(record[4..], unchecked((ushort)recordLength));
            record[6] = HostDirectoryExists(Path.Combine(directory.Path, entryName)) ? (byte)4 : (byte)8;
            record[7] = unchecked((byte)nameLength);
            entryBytes.AsSpan(0, nameLength).CopyTo(record[8..]);
            written += recordLength;
            currentIndex++;
        }

        if (!TryWriteCompat(ctx, bufferAddress, payload.AsSpan(0, written)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        directory.NextIndex = currentIndex;
        ctx[CpuRegister.Rax] = unchecked((ulong)written);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static string[] EnumerateDirectoryEntries(string hostPath)
    {
        // Real getdents always yields "." / ".." before other names. An empty
        // host dir previously returned EOF on the first call (rax=0), which
        // sent GTA's fiWriteAsyncDataWorker down a path that treated the fd as
        // a pointer (AV at 0xB1 on /download0/cloudcache/).
        // Under an app0 mounted from an archive the listing is the union of the cache folder and the archive.
        IEnumerable<string?> onDisk = [];
        try
        {
            if (Directory.Exists(hostPath))
            {
                onDisk = Directory.EnumerateFileSystemEntries(hostPath).Select(Path.GetFileName).ToArray();
            }
        }
        catch (UnauthorizedAccessException)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(hostPath);
        }

        var children = onDisk
            .Concat(GameFileOverlay.List(hostPath))
            .Concat(App0Archive.List(hostPath).Select(static entry => entry.Name))
            .Where(static name => !string.IsNullOrEmpty(name))
            .Distinct(GameFileOverlay.PathComparer)
            .OrderBy(static name => name, StringComparer.OrdinalIgnoreCase);

        return new[] { ".", ".." }.Concat(children).ToArray()!;
    }

    /// <summary>
    /// The inode number for a host path: one path-keyed source shared by
    /// stat's st_ino and getdents' d_fileno, stable across calls and never 0.
    /// Paths are compared the way the host filesystem compares them, so two
    /// spellings of one file on a case-insensitive volume share an inode.
    /// </summary>
    internal static uint ComputeInode(string hostPath)
    {
        string key;
        try
        {
            key = Path.GetFullPath(hostPath);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            key = hostPath;
        }

        if (key.Length > 1)
        {
            key = key.TrimEnd('/', '\\');
        }

        if (HostFsPath.Comparison == StringComparison.OrdinalIgnoreCase)
        {
            key = key.ToUpperInvariant();
        }

        var hash = ComputeDirectoryEntryHash(Encoding.UTF8.GetBytes(key));
        return hash == 0 ? 1u : hash;
    }

    /// <summary>
    /// st_dev: a stable nonzero id per guest mount, so files on different
    /// mounts never compare equal by (st_dev, st_ino).
    /// </summary>
    internal static uint ComputeDeviceId(string hostPath)
    {
        var bestRoot = string.Empty;
        foreach (var root in SnapshotMountRoots())
        {
            if (root.Length > bestRoot.Length &&
                hostPath.StartsWith(root, HostFsPath.Comparison))
            {
                bestRoot = root;
            }
        }

        var hash = ComputeDirectoryEntryHash(Encoding.UTF8.GetBytes(bestRoot)) | 0x8000_0000u;
        return hash;
    }

    private static string[] SnapshotMountRoots()
    {
        lock (_guestMountGate)
        {
            return _guestMounts.Values.ToArray();
        }
    }

    private static uint ComputeDirectoryEntryHash(ReadOnlySpan<byte> utf8Name)
    {
        const uint offsetBasis = 2166136261;
        const uint prime = 16777619;

        var hash = offsetBasis;
        for (var i = 0; i < utf8Name.Length; i++)
        {
            hash ^= utf8Name[i];
            hash *= prime;
        }

        return hash;
    }

    // Read once: these guard statements sit on the per-call file-I/O paths, and
    // every call site is wrapped in the matching flag so a disabled trace never
    // builds its interpolated message. Reading an environment variable (and
    // formatting a path preview) per read cost more than the read itself for
    // titles that stream through pread.
    private static readonly bool _logOpen =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_OPEN"), "1", StringComparison.Ordinal);

    private static void LogOpenTrace(string message)
    {
        if (!_logOpen)
        {
            return;
        }

        Console.Error.WriteLine($"[LOADER][TRACE] {message}");
    }

    private static readonly bool _logIo =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_IO"), "1", StringComparison.Ordinal);

    private static readonly string? _logIoFilter =
        Environment.GetEnvironmentVariable("SHARPEMU_LOG_IO_FILTER");

    private static void LogIoTrace(string operation, string path, string detail)
    {
        if (!_logIo)
        {
            return;
        }

        if (!string.IsNullOrWhiteSpace(_logIoFilter) &&
            path.IndexOf(_logIoFilter, StringComparison.OrdinalIgnoreCase) < 0)
        {
            return;
        }

        Console.Error.WriteLine($"[LOADER][TRACE] {operation} path='{path}' {detail}");
    }

    private static void LogUniqueStatTrace(string guestPath, string hostPath, bool found)
    {
        if (!_logIo)
        {
            return;
        }

        var result = found ? "found" : "not_found";
        lock (_ioTraceGate)
        {
            if (!_tracedStatResults.Add($"{result}\0{guestPath}"))
            {
                return;
            }
        }

        if (_logIo)
        {
            LogIoTrace("stat", guestPath, $"host='{hostPath}' result={result}");
        }
    }

    // A cached miss is only safe where nothing can create the path later:
    // the read-only game image. /temp0, /download0 and /devlog/app are written
    // by the emulator's own libc/save-data layers behind the kernel exports, so
    // caching a miss there would deny a file that now exists.
    private static string? GetNegativeStatCacheKey(string guestPath)
    {
        var normalized = NormalizeGuestStatCachePath(guestPath);
        if (!IsReadOnlyGuestStatPath(normalized))
        {
            return null;
        }

        var hostPath = ResolveGuestPath(normalized!);
        return !string.IsNullOrEmpty(hostPath) && TrustsIndexAbsence(hostPath) ? normalized : null;
    }

    // Several slashes at the start of a path are the same as one.
    private static string CollapseLeadingSlashes(string guestPath) =>
        guestPath.StartsWith("//", StringComparison.Ordinal) ? "/" + guestPath.TrimStart('/') : guestPath;

    private static string? NormalizeGuestStatCachePath(string guestPath)
    {
        // Mount names are matched exactly (ordinal, '/' only): the PS5 VFS is
        // case-sensitive and '\' is an ordinary filename character there.
        var normalized = CollapseLeadingSlashes(guestPath).TrimEnd('/');
        if (normalized.Length == 0)
        {
            return null;
        }

        if (normalized[0] != '/')
        {
            normalized = "/" + normalized;
        }

        return normalized;
    }

    private static bool IsReadOnlyGuestStatPath(string? normalizedGuestPath) =>
        normalizedGuestPath is not null &&
        (string.Equals(normalizedGuestPath, "/app0", StringComparison.Ordinal) ||
         normalizedGuestPath.StartsWith("/app0/", StringComparison.Ordinal) ||
         string.Equals(normalizedGuestPath, "/hostapp", StringComparison.Ordinal) ||
         normalizedGuestPath.StartsWith("/hostapp/", StringComparison.Ordinal));

    private static bool IsNegativeStatCached(string cacheKey)
    {
        lock (_statCacheGate)
        {
            return _negativeStatCache.Contains(cacheKey);
        }
    }

    private static void AddNegativeStatCache(string cacheKey)
    {
        lock (_statCacheGate)
        {
            _negativeStatCache.Add(cacheKey);
        }
    }

    private static void RemoveNegativeStatCache(string cacheKey)
    {
        lock (_statCacheGate)
        {
            _negativeStatCache.Remove(cacheKey);
        }
    }

    private static void AddNegativeStatCacheForGuestPath(string guestPath)
    {
        var cacheKey = GetNegativeStatCacheKey(guestPath);
        if (cacheKey is not null)
        {
            AddNegativeStatCache(cacheKey);
        }
    }

    private static void InvalidateNegativeStatCacheForPathAndAncestors(string guestPath)
    {
        var normalized = NormalizeGuestStatCachePath(guestPath);
        if (normalized is null)
        {
            return;
        }

        lock (_statCacheGate)
        {
            var current = normalized;
            while (true)
            {
                _negativeStatCache.Remove(current);
                var slash = current.LastIndexOf('/');
                if (slash <= 0)
                {
                    break;
                }

                current = current[..slash];
            }

            _negativeStatCache.Remove("/");
        }

        // Whatever the guest just created, deleted or renamed, the host
        // directory listing that described it (and recorded whether it existed)
        // is now stale. Mutations are rare next to resolution, so paying one
        // resolve here keeps every mutating export covered by a single hook.
        var hostPath = ResolveGuestPath(guestPath);
        if (!string.IsNullOrEmpty(hostPath))
        {
            _verifiedMountComponents.TryRemove(hostPath, out _);
            HostDirectoryIndex.Invalidate(hostPath);
        }
    }

    private static void InvalidateAprFileSizeCache(string hostPath)
    {
        try
        {
            hostPath = Path.GetFullPath(hostPath);
        }
        catch
        {
            // The cache key remains the original path when normalization fails.
        }

        _aprFileSizeCache.TryRemove(hostPath, out _);
        _aprMissingImagePaths.TryRemove(hostPath, out _);
        // The directory listing that described this path recorded its length and
        // whether it existed at all; a create, delete, rename or truncate makes
        // both stale, as does the component having been verified.
        _verifiedMountComponents.TryRemove(hostPath, out _);
        HostDirectoryIndex.Invalidate(hostPath);
    }

    /// <summary>
    /// Forgets what is known about a host directory and everything below it, for a directory that SharpEmu itself
    /// deleted or exchanged. A guest call that changes one file forgets that file on its own.
    /// </summary>
    internal static void ForgetHostTree(string hostDirectory)
    {
        hostDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(hostDirectory));
        ForgetTree(_aprFileSizeCache, hostDirectory);
        ForgetTree(_aprMissingImagePaths, hostDirectory);
        ForgetTree(_verifiedMountComponents, hostDirectory);
        HostDirectoryIndex.InvalidateTree(hostDirectory);
        // Last: a file opened with a size from above must not stay open.
        AmprExports.ForgetHostFilesBelow(hostDirectory);
    }

    private static void ForgetTree<T>(ConcurrentDictionary<string, T> cache, string hostDirectory)
    {
        var prefix = hostDirectory + Path.DirectorySeparatorChar;
        cache.TryRemove(hostDirectory, out _);
        foreach (var (path, _) in cache)
        {
            if (path.StartsWith(prefix, HostFsPath.Comparison))
            {
                cache.TryRemove(path, out _);
            }
        }
    }

    private static string PreviewIoBytes(byte[] buffer, int count, int maxBytes)
    {
        if (count <= 0)
        {
            return string.Empty;
        }

        var previewLength = Math.Min(count, maxBytes);
        var text = Encoding.UTF8.GetString(buffer, 0, previewLength);
        return SanitizeTracePreview(text, maxBytes);
    }

    private static string PreviewIoHex(byte[] buffer, int count, int maxBytes)
    {
        if (count <= 0)
        {
            return string.Empty;
        }

        var previewLength = Math.Min(count, maxBytes);
        return Convert.ToHexString(buffer, 0, previewLength);
    }

    private static string PreviewGuestHex(CpuContext ctx, ulong address, int maxBytes)
    {
        if (address == 0 || maxBytes <= 0)
        {
            return string.Empty;
        }

        var bytes = GC.AllocateUninitializedArray<byte>(maxBytes);
        if (!ctx.Memory.TryRead(address, bytes))
        {
            return "<unreadable>";
        }

        return Convert.ToHexString(bytes);
    }

    private static ulong AlignUp(ulong value, ulong alignment)
    {
        if (alignment <= 1)
        {
            return value;
        }

        var mask = alignment - 1;
        return (value + mask) & ~mask;
    }

    private static ulong AlignDown(ulong value, ulong alignment)
    {
        if (alignment <= 1)
        {
            return value;
        }

        var mask = alignment - 1;
        return value & ~mask;
    }

    private static bool TryAddU64(ulong left, ulong right, out ulong sum)
    {
        sum = left + right;
        return sum >= left;
    }

    [SysAbiExport(
        Nid = "AV6ipCNa4Rw",
        ExportName = "strcasecmp",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strcasecmp(CpuContext ctx)
    {
        var left = ctx[CpuRegister.Rdi];
        var right = ctx[CpuRegister.Rsi];
        if (left == 0 || right == 0)
        {
            var recoveryIndex = Interlocked.Increment(ref _nullStrcasecmpRecoveryCount);
            if (recoveryIndex <= 16)
            {
                var otherAddress = left == 0 ? right : left;
                var otherText = otherAddress != 0 && TryReadNullTerminatedUtf8(ctx, otherAddress, 256, out var text)
                    ? text
                    : "<unreadable>";
                _ = ctx.TryReadUInt64(ctx[CpuRegister.Rsp], out var returnRip);
                Console.Error.WriteLine(
                    $"[LOADER][WARNING] strcasecmp null-arg recovery#{recoveryIndex}: ret=0x{returnRip:X16} left=0x{left:X16} right=0x{right:X16} other=\"{otherText}\"");
            }

            // Real strcasecmp(NULL, x) is undefined behaviour and previously crashed inside the
            // LLE-routed implementation. Treat it as "not equal" instead so callers doing
            // `if (strcasecmp(a, b) == 0)` degrade gracefully rather than taking down the guest.
            ctx[CpuRegister.Rax] = left == right ? 0uL : 1uL;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        if (!TryCompareStringsCaseInsensitive(ctx, left, right, limit: ulong.MaxValue, out var compare))
        {
            ctx[CpuRegister.Rax] = 1;
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)compare);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // sprintf/vsprintf are served from the same HLE formatting engine as snprintf/vsnprintf
    // instead of falling through to the game's bundled libc.
    [SysAbiExport(
        Nid = "tcVi5SivF7Q",
        ExportName = "sprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Sprintf(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var formatAddress = ctx[CpuRegister.Rsi];

        if (!TryReadCString(ctx, formatAddress, 1_048_576, out var formatBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var rendered = FormatBytesFromVarArgs(ctx, formatBytes, firstGpArgIndex: 2);
        return WriteSnprintfOutput(ctx, destination, ulong.MaxValue, rendered);
    }

    [SysAbiExport(
        Nid = "jbz9I9vkqkk",
        ExportName = "vsprintf",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Vsprintf(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var formatAddress = ctx[CpuRegister.Rsi];
        var vaListAddress = ctx[CpuRegister.Rdx];

        if (!TryReadCString(ctx, formatAddress, 1_048_576, out var formatBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        TryFormatBytesFromVaList(ctx, formatBytes, vaListAddress, out var rendered);
        return WriteSnprintfOutput(ctx, destination, ulong.MaxValue, rendered);
    }

    // Was unresolved (returning the 0x80020002 sentinel, then crashing when the guest
    // dereferenced it) - the game's own heap instrumentation calls this hook when it
    // detects a corrupted/invalid block, not the emulator's allocator, so this is purely
    // a diagnostic sink: log what was reported and return success so the caller continues.
    [SysAbiExport(
        Nid = "al3JzFI9MQ0",
        ExportName = "sceLibcInternalHeapErrorReportForGame",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceLibcInternal")]
    public static int LibcInternalHeapErrorReportForGame(CpuContext ctx)
    {
        Console.Error.WriteLine(
            $"[LOADER][WARN] sceLibcInternalHeapErrorReportForGame: rdi=0x{ctx[CpuRegister.Rdi]:X16} " +
            $"rsi=0x{ctx[CpuRegister.Rsi]:X16} rdx=0x{ctx[CpuRegister.Rdx]:X16} rcx=0x{ctx[CpuRegister.Rcx]:X16}");
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "ob5xAW4ln-0",
        ExportName = "strchr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strchr(CpuContext ctx)
    {
        var address = ctx[CpuRegister.Rdi];
        var needle = unchecked((byte)ctx[CpuRegister.Rsi]);
        if (address == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        // The terminator counts as part of the scanned range, so strchr(s, '\0')
        // returns a pointer to the string's null byte just like a native libc.
        if (!TryScanCString(ctx, address, needle, findLast: false, out var match))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = match;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [ThreadStatic]
    private static byte[]? _cStringScanChunk;

    // strchr/strrchr run hundreds of thousands of times per second in Astro
    // Bot's XML loader. Mapped guest memory is searched in place; otherwise
    // page-bounded chunks are copied out and searched with the vectorised span
    // helpers. A chunk that cannot be read whole is rescanned byte by byte, so
    // a string ending just before an unmapped byte behaves as before.
    private static bool TryScanCString(CpuContext ctx, ulong address, byte needle, bool findLast, out ulong match)
    {
        const int pageSize = 4096;
        const int firstChunkSize = 256;
        const ulong scanLimit = 1_048_576;
        if (ctx.Memory.TryScanCString(address, needle, findLast, scanLimit, out match))
        {
            return true;
        }

        match = 0;
        Span<byte> firstChunk = stackalloc byte[firstChunkSize];
        ulong offset = 0;
        while (offset < scanLimit)
        {
            var current = address + offset;
            var pageRemaining = pageSize - (int)(current & (pageSize - 1));
            var length = (int)Math.Min((ulong)Math.Min(pageRemaining, offset == 0 ? firstChunkSize : pageSize), scanLimit - offset);
            var chunk = offset == 0
                ? firstChunk[..length]
                : (_cStringScanChunk ??= new byte[pageSize]).AsSpan(0, length);
            if (!TryReadCompat(ctx, current, chunk))
            {
                return TryScanCStringBytewise(ctx, current, needle, findLast, scanLimit - offset, ref match);
            }

            if (!findLast)
            {
                var stop = chunk.IndexOfAny(needle, (byte)0);
                if (stop >= 0)
                {
                    match = chunk[stop] == needle ? current + (ulong)stop : 0;
                    return true;
                }

                offset += (ulong)length;
                continue;
            }

            var nulIndex = chunk.IndexOf((byte)0);
            var searched = nulIndex >= 0 ? chunk[..(nulIndex + 1)] : chunk;
            var found = findLast ? searched.LastIndexOf(needle) : searched.IndexOf(needle);
            if (found >= 0)
            {
                match = current + (ulong)found;
                if (!findLast)
                {
                    return true;
                }
            }

            if (nulIndex >= 0)
            {
                return true;
            }

            offset += (ulong)length;
        }

        return true;
    }

    private static bool TryScanCStringBytewise(
        CpuContext ctx,
        ulong address,
        byte needle,
        bool findLast,
        ulong remaining,
        ref ulong match)
    {
        Span<byte> current = stackalloc byte[1];
        for (ulong index = 0; index < remaining; index++)
        {
            if (!TryReadCompat(ctx, address + index, current))
            {
                return false;
            }

            if (current[0] == needle)
            {
                match = address + index;
                if (!findLast)
                {
                    return true;
                }
            }

            if (current[0] == 0)
            {
                break;
            }
        }

        return true;
    }

    [SysAbiExport(
        Nid = "9yDWMxEFdJU",
        ExportName = "strrchr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strrchr(CpuContext ctx)
    {
        var address = ctx[CpuRegister.Rdi];
        var needle = unchecked((byte)ctx[CpuRegister.Rsi]);
        if (address == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryScanCString(ctx, address, needle, findLast: true, out var match))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = match;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "8u8lPzUEq+U",
        ExportName = "memchr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Memchr(CpuContext ctx)
    {
        var address = ctx[CpuRegister.Rdi];
        var needle = unchecked((byte)ctx[CpuRegister.Rsi]);
        var count = ctx[CpuRegister.Rdx];

        Span<byte> current = stackalloc byte[1];
        for (ulong index = 0; index < count; index++)
        {
            if (!TryReadCompat(ctx, address + index, current))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (current[0] == needle)
            {
                ctx[CpuRegister.Rax] = address + index;
                return (int)OrbisGen2Result.ORBIS_GEN2_OK;
            }
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Ls4tzzhimqQ",
        ExportName = "strcat",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strcat(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var source = ctx[CpuRegister.Rsi];
        if (!TryReadCString(ctx, source, 1_048_576, out var sourceBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryReadCString(ctx, destination, 1_048_576, out var destinationBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        // Overwrite the destination terminator and re-terminate after the copied bytes.
        var appendAddress = destination + (ulong)destinationBytes.Length;
        var payload = new byte[sourceBytes.Length + 1];
        sourceBytes.CopyTo(payload.AsSpan());
        if (!TryWriteCompat(ctx, appendAddress, payload))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "kHg45qPC6f0",
        ExportName = "strncat",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strncat(CpuContext ctx)
    {
        var destination = ctx[CpuRegister.Rdi];
        var source = ctx[CpuRegister.Rsi];
        var limit = ctx[CpuRegister.Rdx];

        // Bounding the source read by the count yields strncat's "at most n bytes"
        // semantics while still stopping early at the source terminator.
        if (!TryReadCString(ctx, source, limit, out var sourceBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryReadCString(ctx, destination, 1_048_576, out var destinationBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var appendAddress = destination + (ulong)destinationBytes.Length;
        var payload = new byte[sourceBytes.Length + 1];
        sourceBytes.CopyTo(payload.AsSpan());
        if (!TryWriteCompat(ctx, appendAddress, payload))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = destination;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "viiwFMaNamA",
        ExportName = "strstr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libc")]
    public static int Strstr(CpuContext ctx)
    {
        var haystack = ctx[CpuRegister.Rdi];
        var needle = ctx[CpuRegister.Rsi];
        if (!TryReadCString(ctx, haystack, 1_048_576, out var haystackBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryReadCString(ctx, needle, 1_048_576, out var needleBytes))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        // An empty needle matches at the start of the haystack.
        if (needleBytes.Length == 0)
        {
            ctx[CpuRegister.Rax] = haystack;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var matchIndex = haystackBytes.AsSpan().IndexOf(needleBytes.AsSpan());
        ctx[CpuRegister.Rax] = matchIndex >= 0 ? haystack + (ulong)matchIndex : 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static long _checkReachabilityMissTraceCount;

    // POSIX access(2)-style path reachability probe used by RAGE EnumerationThread.
    [SysAbiExport(
        Nid = "uWyW3v98sU4",
        ExportName = "sceKernelCheckReachability",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelCheckReachability(CpuContext ctx)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        if (pathAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var hostPath = ResolveGuestPath(guestPath);
        if (HostFileExists(hostPath) || HostDirectoryExists(hostPath))
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        // EnumerationThread probes missing mounts during load; surface guest/host
        // paths so North Yankton stalls are diagnosable without SHARPEMU_LOG_IO.
        var miss = Interlocked.Increment(ref _checkReachabilityMissTraceCount);
        if (miss <= 16 || (miss & (miss - 1)) == 0)
        {
            Console.Error.WriteLine(
                $"[LOADER][TRACE] kernel.check_reachability_miss count={miss} " +
                $"guest='{guestPath}' host='{hostPath}'");
        }

        return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
    }

    [SysAbiExport(
        Nid = "fgIsQ10xYVA",
        ExportName = "sceKernelChmod",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelChmod(CpuContext ctx)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        var mode = unchecked((uint)ctx[CpuRegister.Rsi]);
        if (pathAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var hostPath = ResolveGuestPath(guestPath, out var readOnly);
        // The read-only rule of the other path mutators (unlink, rmdir, mkdir, rename).
        if ((readOnly && hostPath.Length != 0) || IsReadOnlyGuestMutationPath(guestPath))
        {
            if (_logOpen)
            {
                LogOpenTrace($"chmod readonly path='{guestPath}' host='{hostPath}' mode=0x{mode:X}");
            }
            return KernelReadOnlyFileSystem;
        }

        if (!File.Exists(hostPath) && !Directory.Exists(hostPath))
        {
            AddNegativeStatCacheForGuestPath(guestPath);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (_logOpen)
        {
            LogOpenTrace($"chmod path='{guestPath}' host='{hostPath}' mode=0x{mode:X}");
        }

        // The same as fchmod: the guest's bits are what stat reports, the host file keeps what the emulator needs.
        var error = KernelPosixCompatExports.SetGuestMode(hostPath, Directory.Exists(hostPath), (int)mode);
        if (error != 0)
        {
            return OrbisErrno.ToSceKernelError(error);
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // utimes: times[0] is the access time and times[1] the modification time, each a timeval of seconds and
    // microseconds; a null array sets both to the current time.
    [SysAbiExport(
        Nid = "0Cq8ipKr9n0",
        ExportName = "sceKernelUtimes",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelUtimes(CpuContext ctx)
    {
        var pathAddress = ctx[CpuRegister.Rdi];
        var timesAddress = ctx[CpuRegister.Rsi];
        if (pathAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryReadNullTerminatedUtf8(ctx, pathAddress, MaxGuestStringLength, out var guestPath))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        // One resolution through the mounts: an entry that only the mounted archive holds exists as a loose file does.
        // A path no mount resolves names nothing; a blank one must not reach the mod overlay, whose lookups reject it.
        var hostPath = ResolveGuestPath(guestPath, out var readOnly);
        if (string.IsNullOrWhiteSpace(hostPath) || (!HostFileExists(hostPath) && !HostDirectoryExists(hostPath)))
        {
            AddNegativeStatCacheForGuestPath(guestPath);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (readOnly || IsReadOnlyGuestMutationPath(guestPath))
        {
            // The app mounts are read-only filesystems: the path resolves, then setting its attributes fails with
            // EROFS, as FreeBSD's ufs_setattr reports on an MNT_RDONLY mount (and as unlink, rename and a writing
            // open here do).
            LogOpenTrace($"utimes readonly path='{guestPath}' host='{hostPath}'");
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_EROFS;
        }

        var accessed = DateTime.UtcNow;
        var modified = accessed;
        if (timesAddress != 0)
        {
            // Field by field: the two timevals can lie in two separately mapped regions.
            if (!ctx.TryReadUInt64(timesAddress, out var accessSeconds) ||
                !ctx.TryReadUInt64(timesAddress + 8, out var accessMicroseconds) ||
                !ctx.TryReadUInt64(timesAddress + 16, out var modifiedSeconds) ||
                !ctx.TryReadUInt64(timesAddress + 24, out var modifiedMicroseconds))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            // Both are checked before either is set: a time the host cannot record changes neither.
            if (!TryConvertUtimesTimeval(unchecked((long)accessSeconds), unchecked((long)accessMicroseconds), out accessed) ||
                !TryConvertUtimesTimeval(unchecked((long)modifiedSeconds), unchecked((long)modifiedMicroseconds), out modified))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
            }
        }

        // A directory a mod supplies takes its times where stat reads them: in the mod's own folder.
        var isFile = File.Exists(hostPath);
        var target = isFile ? hostPath : GameFileOverlay.DirectorySource(hostPath) ?? hostPath;
        try
        {
            if (!isFile && Directory.Exists(target))
            {
                Directory.SetLastAccessTimeUtc(target, accessed);
                Directory.SetLastWriteTimeUtc(target, modified);
            }
            else
            {
                File.SetLastAccessTimeUtc(target, accessed);
                File.SetLastWriteTimeUtc(target, modified);
            }
        }
        catch (ArgumentOutOfRangeException)
        {
            // Both times were checked against the host's range above; a host that still refuses one is reported so.
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }
        catch (UnauthorizedAccessException)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(target);
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_PERMISSION_DENIED;
        }
        catch (IOException exception)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] utimes failed path='{guestPath}' host='{target}': {exception.GetType().Name}: {exception.Message}");
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_PERMISSION_DENIED;
        }

        LogOpenTrace($"utimes path='{guestPath}' host='{target}' accessed={accessed:O} modified={modified:O}");
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static bool TryCompareStringsCaseInsensitive(
        CpuContext ctx,
        ulong left,
        ulong right,
        ulong limit,
        out int compare)
    {
        compare = 0;
        Span<byte> leftBuffer = stackalloc byte[1];
        Span<byte> rightBuffer = stackalloc byte[1];
        for (ulong index = 0; index < limit; index++)
        {
            if (!TryReadCompat(ctx, left + index, leftBuffer) ||
                !TryReadCompat(ctx, right + index, rightBuffer))
            {
                return false;
            }

            var leftValue = leftBuffer[0];
            var rightValue = rightBuffer[0];
            var leftLower = ToAsciiLower(leftValue);
            var rightLower = ToAsciiLower(rightValue);
            if (leftLower != rightLower)
            {
                compare = leftLower - rightLower;
                return true;
            }

            if (leftValue == 0)
            {
                return true;
            }
        }

        return true;
    }

    private static byte ToAsciiLower(byte value) =>
        value is >= (byte)'A' and <= (byte)'Z' ? (byte)(value + 32) : value;
}
