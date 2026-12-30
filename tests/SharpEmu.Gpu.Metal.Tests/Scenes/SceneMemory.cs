// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>The guest address space a scene's page guard protects: everything succeeds.</summary>
internal sealed class SceneAddressSpace : IGuestAddressSpace
{
    public ulong ProtectionPageSize => TrackerLayout.PageBytes;

    public bool TryProtect(ulong address, ulong size, GuestPageProtection protection) => true;

    public ulong AllocateAt(ulong desiredAddress, ulong size, bool executable = true, bool allowAlternative = true) => throw new NotSupportedException();
    public bool TryBackFixedRange(ulong address, ulong size, bool executable) => throw new NotSupportedException();
    public bool TryAllocateAtOrAbove(ulong desiredAddress, ulong size, bool executable, ulong alignment, out ulong actualAddress) => throw new NotSupportedException();
    public bool TryEnsureRangeCommitted(ulong address, ulong size) => throw new NotSupportedException();
    public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address) => throw new NotSupportedException();
    public bool TryFreeGuestMemory(ulong address) => throw new NotSupportedException();
}

/// <summary>
/// One page-aligned native block seen as guest memory at <see cref="Base"/>: the GPU and
/// the CPU share it exactly as they share the guest's direct memory.
/// </summary>
internal sealed unsafe class SceneMemory : IGuestBackedSpace, ICpuMemory, IDisposable
{
    public const ulong Base = 0x2_0000_0000;
    // SHARPEMU_SCENE_MEMORY_MB=<n> sizes the block (64 by default). A larger one is mapped anonymously, so the
    // pages a scene never touches cost nothing, and it spans as many guest windows as a title's address table does.
    private const ulong DefaultSize = 64 * 1024 * 1024;
    public static readonly ulong Size =
        (ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_SCENE_MEMORY_MB"), out var megabytes) && megabytes > 64 ? megabytes * 1024 * 1024 : DefaultSize);
    private readonly void* _block;
    private ulong _next;
    // Sub-ranges a scene unmapped (sorted, disjoint, page aligned). Empty for every scene that never unmaps: the shared block
    // behaves as before.
    private readonly object _holesGate = new();
    private (ulong Start, ulong End)[] _holes = [];

    // What BackingAliasSnapshot answers: another object after every change of the mapping, as SharedBackingViews publishes one.
    private object _mapping = new();

    // SHARPEMU_SCENE_MEMORY_VIEWS=<n> (benches): the block is looked up as n views of 64 KiB, as a title's memory is (some
    // 200,000 of them for 14 GB), those past the block lying beside it. Unset, a range is two compares.
    private static readonly int ViewCount =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_SCENE_MEMORY_VIEWS"), out var views) && views > 0 ? views : 0;
    private readonly Views? _views;

    // The snapshot SharedBackingViews publishes. It is internal to SharpEmu.HLE, which has no friend here
    // (ExtractedPackageContractTests), so it is bound once and called through delegates.
    private sealed class Views
    {
        private delegate bool ResolveSpan(ulong address, ulong size, out ulong offset);

        private readonly Func<ulong, ulong, bool> _covers;
        private readonly ResolveSpan _resolveSpan;

        public Views(SortedList<ulong, ViewRecord> records)
        {
            var type = typeof(SharedBackingViews).GetNestedType("ViewSnapshot", BindingFlags.NonPublic)!;
            var snapshot = type.GetMethod("Build", [typeof(SortedList<ulong, ViewRecord>)])!.Invoke(null, [records])!;
            _covers = type.GetMethod("Covers")!.CreateDelegate<Func<ulong, ulong, bool>>(snapshot);
            _resolveSpan = type.GetMethod("TryResolveSpan")!.CreateDelegate<ResolveSpan>(snapshot);
        }

        public bool Covers(ulong address, ulong size) => _covers(address, size);

        public bool TryResolveSpan(ulong address, ulong size, out ulong offset) => _resolveSpan(address, size, out offset);
    }

    private static Views BuildViews(ulong origin, ulong length)
    {
        const ulong view = 0x10000;
        var records = new SortedList<ulong, ViewRecord>(ViewCount);
        // The block's views in the middle of the others, so that a search takes as many steps as in a title.
        var count = Math.Max((ulong)ViewCount, length / view);
        var before = Math.Min((count - (length / view)) / 2, (origin / view) - 1);
        for (var index = 0UL; index < count; index++)
        {
            // Beside the block, neighbours in guest space are none in the backing.
            var address = origin - (before * view) + (index * view);
            var inBlock = address >= origin && address - origin < length;
            records.Add(address, new ViewRecord(address, view, inBlock ? address - origin : length + ((count - index) * view), HostPageProtection.ReadWrite));
        }

        return new Views(records);
    }

    [DllImport("libSystem.dylib", EntryPoint = "mmap")]
    private static extern nint mmap(nint address, nuint length, int protection, int flags, int descriptor, long offset);

    [DllImport("libSystem.dylib", EntryPoint = "munmap")]
    private static extern int munmap(nint address, nuint length);

    private static void* Map(ulong size)
    {
        // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON.
        var block = mmap(0, (nuint)size, 3, 0x1002, -1, 0);
        return block == -1 ? throw new InvalidOperationException($"Scene memory of 0x{size:X} bytes could not be mapped.") : (void*)block;
    }

    /// <summary>The scene block every scene shares a registration of: <see cref="Base"/>, <see cref="Size"/> bytes.</summary>
    public SceneMemory() : this(Base, Size)
    {
    }

    /// <summary>A block of its own at <paramref name="origin"/> (a scene that registers, maps and unmaps it itself; see SceneRig).</summary>
    public SceneMemory(ulong origin, ulong length)
    {
        Origin = origin;
        Length = length;
        _next = origin;
        _block = length > DefaultSize ? Map(length) : NativeMemory.AlignedAlloc((nuint)length, 16384);
        if (length <= DefaultSize) NativeMemory.Clear(_block, (nuint)length);
        if (ViewCount != 0) _mapping = _views = BuildViews(origin, length);
    }

    public object? BackingAliasSnapshot => Volatile.Read(ref _mapping);

    /// <summary>First guest address of this block.</summary>
    public ulong Origin { get; }

    /// <summary>Bytes of this block.</summary>
    public ulong Length { get; }

    public void Dispose()
    {
        if (Length > DefaultSize) munmap((nint)_block, (nuint)Length);
        else NativeMemory.AlignedFree(_block);
    }

    /// <summary>
    /// Unmaps a sub-range: it reads, writes and answers IsBackedRange as unmapped until <see cref="MapRange"/>. The bytes stay
    /// in the block, so a scene can poison a range before it unmaps it and see whether anything reads it.
    /// </summary>
    public void UnmapRange(ulong address, ulong size) => ChangeHoles(address, size, unmap: true);

    /// <summary>Maps a sub-range again, with the bytes it held when it was unmapped.</summary>
    public void MapRange(ulong address, ulong size) => ChangeHoles(address, size, unmap: false);

    /// <summary>The unmapped sub-ranges now, as [start, end).</summary>
    public (ulong Start, ulong End)[] UnmappedRanges
    {
        get
        {
            lock (_holesGate) return [.. _holes];
        }
    }

    /// <summary>The mapped sub-ranges of the block now, as [start, end).</summary>
    public List<(ulong Start, ulong End)> MappedRanges()
    {
        var mapped = new List<(ulong, ulong)>();
        var cursor = Origin;
        foreach (var (start, end) in UnmappedRanges)
        {
            if (start > cursor) mapped.Add((cursor, start));
            cursor = end;
        }

        if (cursor < Origin + Length) mapped.Add((cursor, Origin + Length));
        return mapped;
    }

    private void ChangeHoles(ulong address, ulong size, bool unmap)
    {
        if (size == 0 || address < Origin || address - Origin + size > Length)
            throw new ArgumentOutOfRangeException(nameof(address), $"0x{address:X16}+0x{size:X} is outside the block.");
        var end = address + size;
        lock (_holesGate)
        {
            var next = new List<(ulong Start, ulong End)>();
            foreach (var (start, holeEnd) in _holes)
            {
                // Take the part of the range out of every hole; unmapping adds it back below.
                if (holeEnd <= address || start >= end)
                {
                    next.Add((start, holeEnd));
                    continue;
                }

                if (start < address) next.Add((start, address));
                if (holeEnd > end) next.Add((end, holeEnd));
            }

            if (unmap) next.Add((address, end));
            next.Sort();
            var merged = new List<(ulong Start, ulong End)>();
            foreach (var hole in next)
            {
                if (merged.Count > 0 && merged[^1].End >= hole.Start) merged[^1] = (merged[^1].Start, Math.Max(merged[^1].End, hole.End));
                else merged.Add(hole);
            }

            Volatile.Write(ref _holes, [.. merged]);
            Volatile.Write(ref _mapping, new object());
        }
    }

    /// <summary>Hands out guest memory from a bump allocator.</summary>
    public ulong Allocate(ulong size, ulong alignment = 256)
    {
        var address = (_next + alignment - 1) & ~(alignment - 1);
        if (address + size > Origin + Length)
        {
            throw new InvalidOperationException($"Scene memory is exhausted: size=0x{size:X}.");
        }

        _next = address + size;
        return address;
    }

    public ulong Upload(ReadOnlySpan<byte> data, ulong alignment = 256)
    {
        var address = Allocate((ulong)Math.Max(data.Length, 4), alignment);
        Write(address, data);
        return address;
    }

    public ulong Upload<T>(ReadOnlySpan<T> data, ulong alignment = 256) where T : unmanaged =>
        Upload(MemoryMarshal.AsBytes(data), alignment);

    public void Write(ulong address, ReadOnlySpan<byte> data)
    {
        if (!TryWrite(address, data))
        {
            throw new InvalidOperationException($"Scene memory write is out of range: 0x{address:X16}+0x{data.Length:X}.");
        }
    }

    public void Write<T>(ulong address, ReadOnlySpan<T> data) where T : unmanaged => Write(address, MemoryMarshal.AsBytes(data));

    public void Write32(ulong address, uint value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        Write(address, bytes);
    }

    public void Write64(ulong address, ulong value)
    {
        Span<byte> bytes = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        Write(address, bytes);
    }

    /// <summary>The bytes as memory holds them now, without any GPU synchronization.</summary>
    public byte[] ReadRaw(ulong address, int length)
    {
        var bytes = new byte[length];
        if (!TryRead(address, bytes))
        {
            throw new InvalidOperationException($"Scene memory read is out of range: 0x{address:X16}+0x{length:X}.");
        }

        return bytes;
    }

    private bool Contains(ulong address, ulong length)
    {
        if (address < Origin || address - Origin + length > Length) return false;
        if (_views is { } views && !views.Covers(address, Math.Max(length, 1))) return false;
        var holes = Volatile.Read(ref _holes);
        if (holes.Length == 0) return true;
        var end = address + Math.Max(length, 1);
        foreach (var (start, holeEnd) in holes)
        {
            if (address < holeEnd && start < end) return false;
        }

        return true;
    }

    public bool TryHoldRange(ulong address, ulong size) => false;
    public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) { address = 0; return false; }
    public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) { failure = HostViewFailure.None; return false; }
    public bool TryUnmapBacked(ulong address, ulong size) => false;
    public bool TryClearBacking(ulong offset, ulong size) => false;
    public bool IsBackedView(ulong address) => Contains(address, 1);
    public bool IsBackedRange(ulong address, ulong size) => Contains(address, size) && !MeetsNoAlias(address, size);
    public (ulong Base, ulong Size) BackingAliasRange => ((ulong)_block, Length);

    public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias)
    {
        if (View.Size != 0 && address >= View.Address && address + size <= View.Address + View.Size)
            address = View.Target + (address - View.Address);
        if (_views is { } views && _holes.Length == 0 && NoAlias.Size == 0)
        {
            alias = views.TryResolveSpan(address, size, out var offset) && offset + size <= Length ? (ulong)_block + offset : 0;
            return alias != 0;
        }

        alias = IsBackedRange(address, size) ? (ulong)_block + (address - Origin) : 0;
        return alias != 0;
    }

    /// <summary>A mapped range with no backing alias: the CPU reads and writes it, IsBackedRange answers false.</summary>
    public (ulong Address, ulong Size) NoAlias
    {
        get => _noAlias;
        set
        {
            _noAlias = value;
            Volatile.Write(ref _mapping, new object());
        }
    }

    private (ulong Address, ulong Size) _noAlias;

    /// <summary>
    /// A range the GPU sees the backing of another through, as a title maps one physical range at two addresses. The CPU
    /// side does not follow: a scene writes and fills through Target.
    /// </summary>
    public (ulong Address, ulong Target, ulong Size) View
    {
        get => _view;
        set
        {
            _view = value;
            Volatile.Write(ref _mapping, new object());
        }
    }

    private (ulong Address, ulong Target, ulong Size) _view;

    private bool MeetsNoAlias(ulong address, ulong size) =>
        NoAlias.Size != 0 && address < NoAlias.Address + NoAlias.Size && NoAlias.Address < address + size;

    public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => TryWrite(address, data);

    public bool TryReadBacking(ulong address, Span<byte> data) => TryRead(address, data);

    public bool TryRead(ulong virtualAddress, Span<byte> destination)
    {
        if (!Contains(virtualAddress, (ulong)destination.Length)) return false;
        new ReadOnlySpan<byte>((byte*)_block + (virtualAddress - Origin), destination.Length).CopyTo(destination);
        return true;
    }

    /// <summary>
    /// Called around every CPU write with its range, and whether it has landed, as an address space that reports its
    /// writes to the image cache does. Null, as for most scenes, writes with no announcement.
    /// </summary>
    public Action<ulong, ulong, bool>? WriteAnnounced { get; set; }

    public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
    {
        if (!Contains(virtualAddress, (ulong)source.Length)) return false;
        var announced = WriteAnnounced;
        announced?.Invoke(virtualAddress, (ulong)source.Length, false);
        source.CopyTo(new Span<byte>((byte*)_block + (virtualAddress - Origin), source.Length));
        announced?.Invoke(virtualAddress, (ulong)source.Length, true);
        return true;
    }

    public bool CanRead(ulong address, ulong size) => Contains(address, size);
}
