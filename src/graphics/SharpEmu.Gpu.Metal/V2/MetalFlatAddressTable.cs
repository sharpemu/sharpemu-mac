// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>What the notes of reported pages point at in the feedback words (<see cref="MetalDeviceAddressReach"/>).</summary>
internal readonly record struct MetalFlatFeedback(uint GranuleBit, uint TrapBit, uint TrapPages, bool Shadow);

/// <summary>
/// The device-address table with the flat table of <see cref="DeviceAddressFlatLayout"/> in front of its ranges
/// (SHARPEMU_MSL_FLAT_ADDRESSES), kept in GPU memory from one submission to the next.
///
/// <para>
/// One buffer holds everything, since a leaf is named by its distance from the top. Its first part is cut into heads, each a
/// top, the ranges and their granule index: one version of the table. The rest is cut into leaves. The first of those is empty
/// and stands for every 32 MiB of guest addresses with nothing mapped.
/// </para>
///
/// <para>
/// What a submission can read is never changed. When the entries or the named windows move, a new head is written, and new
/// leaves for the guest addresses whose entries differ from the version before; it shares the others. While a title loads the
/// table changes with nearly every submission, a few leaves each time, where writing all of them is ~6 MB.
/// The head and leaves a version replaced are free once the last submission that read it completed and one more began, as
/// in <see cref="MetalDeviceAddressTableVersions"/>. When none is free the next version goes whole into a larger buffer.
/// </para>
/// </summary>
internal sealed class MetalFlatAddressTable(MetalGuestMemory memory, MetalFlatFeedback feedback) : IDisposable
{
    private const int EntryBytes = MetalDeviceAddressTable.EntryBytes;
    private const int FirstHeads = 8;
    private const int FirstLeaves = 1024;
    private const ulong MaxBufferBytes = 1UL << 30;

    /// <summary>Whether the host writes the flat table and the shaders read it: one variable for both.</summary>
    internal static bool Enabled { get; } = SharpEmu.ShaderCompiler.Metal.Gen5MslCodegenOptions.FromEnvironment.FlatDeviceAddresses;

    private sealed class Arena
    {
        public nint Buffer;
        public nint Contents;
        public ulong GpuAddress;
        public ulong Size;
        public int HeadBytes;
        public int Heads;
        public int Leaves;
        public readonly Stack<int> FreeHeads = new();
        public readonly Stack<int> FreeLeaves = new();

        public ulong LeavesAt => (ulong)HeadBytes * (ulong)Heads;

        public ulong HeadAt(int head) => (ulong)HeadBytes * (ulong)head;

        // From the start of a head to a leaf, in words.
        public uint LeafFrom(int head, int leaf) =>
            (uint)((LeavesAt - HeadAt(head) + ((ulong)leaf * DeviceAddressFlatLayout.LeafBytes)) / sizeof(uint));

        public unsafe Span<byte> Bytes(ulong at, int length) => new((byte*)Contents + at, length);

        public Span<uint> Leaf(int leaf) => MemoryMarshal.Cast<byte, uint>(
            Bytes(LeavesAt + ((ulong)leaf * DeviceAddressFlatLayout.LeafBytes), DeviceAddressFlatLayout.LeafBytes));
    }

    // A version of the table, and the leaves only it and the ones before it hold, known when the next one is written.
    private sealed class Held
    {
        public required Arena Arena;
        public int Head;
        public ulong LastUsedSerial;
        public readonly List<int> Replaced = new();
    }

    // The versions in the order they were written, the current one last. An earlier one is never read later than a later one.
    private readonly List<Held> _versions = new();
    private readonly MetalWindowSet _named = new();
    private long _generation = long.MinValue;
    private bool _flagged;

    // The current version's ranges as written, and the leaf of each granule that has one.
    private byte[] _ranges = [];
    private int _rangeBytes;
    private readonly int[] _leaves = new int[DeviceAddressFlatLayout.Granules];
    private byte[] _nextRanges = [];
    private Arena? _arena;
    private int _versionCount;

    private long _writes;
    private long _leafWrites;
    private long _kept;

    /// <summary>Names the table <see cref="Take"/> returned last: no two tables have the same.</summary>
    public ulong Version { get; private set; }

    /// <summary>Tables and leaves written and calls that took the last one, since the last <see cref="TakeCounters"/> (tests).</summary>
    internal (long Writes, long LeafWrites, long Kept) Counts =>
        (Interlocked.Read(ref _writes), Interlocked.Read(ref _leafWrites), Interlocked.Read(ref _kept));

    /// <summary>The buffer of the last table returned and where its ranges start in it (tests).</summary>
    internal nint Buffer => _versions[^1].Arena.Buffer;

    internal ulong Offset => _versions[^1].Arena.HeadAt(_versions[^1].Head) + DeviceAddressFlatLayout.TopBytes;

    internal nint Contents => _versions[^1].Arena.Contents + (nint)Offset;

    internal int VersionCount => _versions.Count;

    /// <summary>The last submission that reads the table <see cref="Take"/> returned as <paramref name="address"/>; 0 when it is gone (tests).</summary>
    internal ulong LastUsed(ulong address) => _versions.FirstOrDefault(held => AddressOf(held) == address)?.LastUsedSerial ?? 0;

    /// <summary>The GPU address of the ranges, behind their flat table, for the submission being recorded.</summary>
    public ulong Take(MetalDeviceAddressTable table, MetalWindowSet? namedWindows, ulong submission, ulong completed)
    {
        if (_versions.Count != 0 && _generation == table.Generation && _flagged == (namedWindows is not null) &&
            (namedWindows is null || namedWindows.SetEquals(_named)))
        {
            Interlocked.Increment(ref _kept);
            return Use(_versions[^1], submission);
        }

        Free(submission, completed);
        var bytes = table.ByteSize;
        if (_nextRanges.Length < bytes)
        {
            _nextRanges = new byte[bytes + (bytes / 4)];
        }

        table.Write(_nextRanges.AsSpan(0, bytes), namedWindows);
        var rangeBytes = table.Count * EntryBytes;
        var current = _versions.Count == 0 ? null : _versions[^1];
        var changed = ChangedGranules(_nextRanges.AsSpan(0, rangeBytes), _ranges.AsSpan(0, _rangeBytes));
        var held = current is not null && TryWrite(current, changed, bytes, rangeBytes) is { } next ? next : WriteWhole(bytes, rangeBytes);
        _versions.Add(held);
        Volatile.Write(ref _arena, held.Arena);
        _versionCount = _versions.Count;
        (_ranges, _nextRanges, _rangeBytes) = (_nextRanges, _ranges, rangeBytes);
        (_generation, _flagged) = (table.Generation, namedWindows is not null);
        if (namedWindows is not null)
        {
            _named.CopyFrom(namedWindows);
        }

        Version++;
        Interlocked.Increment(ref _writes);
        return Use(held, submission);
    }

    /// <summary>
    /// A draw that took its table in submission <paramref name="prepared"/> or later is encoded in <paramref name="submission"/>:
    /// what those submissions took is that one's too.
    /// </summary>
    public void HoldSince(ulong prepared, ulong submission)
    {
        foreach (var held in _versions)
        {
            if (held.LastUsedSerial >= prepared && held.LastUsedSerial < submission)
            {
                Use(held, submission);
            }
        }
    }

    /// <summary>The counters since the last call, and the buffer as it is.</summary>
    public string TakeCounters()
    {
        // Read from another thread than the one that takes tables.
        var arena = Volatile.Read(ref _arena);
        return string.Create(
            CultureInfo.InvariantCulture,
            $"da_flat=[writes={Interlocked.Exchange(ref _writes, 0)} leaves={Interlocked.Exchange(ref _leafWrites, 0)} " +
            $"kept={Interlocked.Exchange(ref _kept, 0)} versions={_versionCount} mb={(arena?.Size ?? 0) >> 20} " +
            $"free_leaves={arena?.FreeLeaves.Count ?? 0}]");
    }

    /// <summary>Releases the buffers; no submission may be running.</summary>
    public void Dispose()
    {
        foreach (var arena in _versions.Select(static held => held.Arena).Distinct().ToArray())
        {
            Release(arena);
        }

        _versions.Clear();
        _arena = null;
    }

    private ulong Use(Held held, ulong submission)
    {
        held.LastUsedSerial = Math.Max(held.LastUsedSerial, submission);
        memory.NoteKeptResident(held.Arena.Buffer);
        return AddressOf(held);
    }

    private static ulong AddressOf(Held held) => held.Arena.GpuAddress + held.Arena.HeadAt(held.Head) + DeviceAddressFlatLayout.TopBytes;

    // Gives back what versions no submission reads any more held. The current one stays.
    private void Free(ulong submission, ulong completed)
    {
        while (_versions.Count > 1 && _versions[0].LastUsedSerial <= completed && _versions[0].LastUsedSerial + 1 < submission)
        {
            var held = _versions[0];
            _versions.RemoveAt(0);
            held.Arena.FreeHeads.Push(held.Head);
            foreach (var leaf in held.Replaced)
            {
                held.Arena.FreeLeaves.Push(leaf);
            }

            if (!ReferenceEquals(held.Arena, _versions[0].Arena))
            {
                Release(held.Arena);
            }
        }
    }

    private static ReadOnlySpan<ulong> Words(ReadOnlySpan<byte> ranges) => MemoryMarshal.Cast<byte, ulong>(ranges);

    private static (ulong First, ulong End) GranulesOf(ReadOnlySpan<ulong> words, int entry)
    {
        var first = words[entry * 3];
        var end = first + (words[(entry * 3) + 1] & MetalDeviceAddressTable.PageCountMask);
        if (end > DeviceAddressFlatLayout.EndPage)
        {
            throw GpuFatal.Fatal(
                $"A mapped guest range lies above what the flat device-address table covers: pages=0x{first:X}..0x{end:X} " +
                $"limit=0x{DeviceAddressFlatLayout.EndPage:X} (SHARPEMU_MSL_FLAT_ADDRESSES=0 has no limit).");
        }

        return (first >> DeviceAddressFlatLayout.LeafPageBits, (end - 1) >> DeviceAddressFlatLayout.LeafPageBits);
    }

    // The granules some entry differs in between two tables: both are sorted, so entries equal in both are passed together,
    // and what only one of them holds changes the granules it lies in.
    private static SortedSet<int> ChangedGranules(ReadOnlySpan<byte> next, ReadOnlySpan<byte> before)
    {
        var changed = new SortedSet<int>();
        ReadOnlySpan<ulong> one = Words(next), other = Words(before);
        int left = 0, right = 0, leftCount = one.Length / 3, rightCount = other.Length / 3;
        while (left < leftCount || right < rightCount)
        {
            if (left < leftCount && right < rightCount)
            {
                var same = one[(left * 3)..].CommonPrefixLength(other[(right * 3)..]) / 3;
                left += same;
                right += same;
                if (same != 0)
                {
                    continue;
                }
            }

            var takesLeft = right == rightCount || (left < leftCount && one[left * 3] <= other[right * 3]);
            var takesRight = left == leftCount || (right < rightCount && other[right * 3] <= one[left * 3]);
            if (takesLeft)
            {
                Add(changed, one, left++);
            }

            if (takesRight)
            {
                Add(changed, other, right++);
            }
        }

        return changed;

        static void Add(SortedSet<int> changed, ReadOnlySpan<ulong> words, int entry)
        {
            var (first, last) = GranulesOf(words, entry);
            for (var granule = first; granule <= last; granule++)
            {
                changed.Add((int)granule);
            }
        }
    }

    // The next version beside the current one; null when its buffer has no room.
    private Held? TryWrite(Held current, SortedSet<int> changed, int bytes, int rangeBytes)
    {
        var arena = current.Arena;
        if (DeviceAddressFlatLayout.TopBytes + bytes > arena.HeadBytes || arena.FreeHeads.Count == 0 || arena.FreeLeaves.Count < changed.Count)
        {
            return null;
        }

        var held = new Held { Arena = arena, Head = arena.FreeHeads.Pop() };
        var words = Words(_nextRanges.AsSpan(0, rangeBytes));
        var entry = 0;
        foreach (var granule in changed)
        {
            if (_leaves[granule] != 0)
            {
                current.Replaced.Add(_leaves[granule]);
            }

            _leaves[granule] = WriteLeaf(arena, words, granule, ref entry);
        }

        WriteHead(arena, held.Head, bytes);
        return held;
    }

    private Held WriteWhole(int bytes, int rangeBytes)
    {
        var words = Words(_nextRanges.AsSpan(0, rangeBytes));
        var granules = new SortedSet<int>();
        for (var index = 0; index < words.Length / 3; index++)
        {
            var (first, last) = GranulesOf(words, index);
            for (var granule = first; granule <= last; granule++)
            {
                granules.Add((int)granule);
            }
        }

        var before = _versions.Count == 0 ? null : _versions[^1].Arena;
        var headBytes = (DeviceAddressFlatLayout.TopBytes + bytes + (bytes / 4) + 0xFFFF) & ~0xFFFF;
        var arena = new Arena
        {
            HeadBytes = Math.Max(headBytes, before?.HeadBytes ?? 0),
            Heads = before is null ? FirstHeads : before.FreeHeads.Count == 0 ? before.Heads * 2 : before.Heads,
            Leaves = Math.Max(granules.Count * 2, before is null ? FirstLeaves : before.FreeLeaves.Count < granules.Count ? before.Leaves * 2 : before.Leaves),
        };
        arena.Size = arena.LeavesAt + ((ulong)arena.Leaves * DeviceAddressFlatLayout.LeafBytes);
        if (arena.Size > MaxBufferBytes)
        {
            throw GpuFatal.Fatal(
                $"The flat device-address table outgrew its limit: bytes=0x{arena.Size:X} heads={arena.Heads} leaves={arena.Leaves} " +
                $"versions={_versions.Count} granules={granules.Count}.");
        }

        arena.Buffer = memory.CreateResidentSharedBuffer(arena.Size, "device-address.flat", out arena.Contents, out arena.GpuAddress);
        for (var head = arena.Heads - 1; head > 0; head--)
        {
            arena.FreeHeads.Push(head);
        }

        for (var leaf = arena.Leaves - 1; leaf > 0; leaf--)
        {
            arena.FreeLeaves.Push(leaf);
        }

        arena.Leaf(0).Clear();
        Array.Clear(_leaves);
        var entry = 0;
        foreach (var granule in granules)
        {
            _leaves[granule] = WriteLeaf(arena, words, granule, ref entry);
        }

        WriteHead(arena, 0, bytes);
        return new Held { Arena = arena };
    }

    // The top, the ranges and their index.
    private void WriteHead(Arena arena, int head, int bytes)
    {
        var top = MemoryMarshal.Cast<byte, uint>(arena.Bytes(arena.HeadAt(head), DeviceAddressFlatLayout.TopBytes));
        var empty = arena.LeafFrom(head, 0);
        for (var granule = 0; granule < _leaves.Length; granule++)
        {
            top[granule] = empty + ((uint)_leaves[granule] * DeviceAddressFlatLayout.LeafWords);
        }

        top[_leaves.Length..].Fill(empty);
        _nextRanges.AsSpan(0, bytes).CopyTo(arena.Bytes(arena.HeadAt(head) + DeviceAddressFlatLayout.TopBytes, bytes));
    }

    // Writes the leaf of a granule into a free one and returns it; 0, the empty one, when no entry lies in the granule.
    // Granules come in ascending order: entry is the first that can matter for this one and is moved along.
    private int WriteLeaf(Arena arena, ReadOnlySpan<ulong> words, int granule, ref int entry)
    {
        var start = (ulong)granule << DeviceAddressFlatLayout.LeafPageBits;
        var count = words.Length / 3;
        while (entry < count && words[entry * 3] + (words[(entry * 3) + 1] & MetalDeviceAddressTable.PageCountMask) <= start)
        {
            entry++;
        }

        if (entry == count || words[entry * 3] >= start + DeviceAddressFlatLayout.LeafPages)
        {
            return 0;
        }

        var slot = arena.FreeLeaves.Pop();
        var leaf = arena.Leaf(slot);
        leaf.Clear();
        for (var index = entry; index < count && words[index * 3] < start + DeviceAddressFlatLayout.LeafPages; index++)
        {
            WriteRun(leaf, (ulong)granule, words[index * 3], words[(index * 3) + 1], words[(index * 3) + 2]);
        }

        Interlocked.Increment(ref _leafWrites);
        return slot;
    }

    private void WriteRun(Span<uint> leaf, ulong granule, ulong firstPage, ulong flags, ulong gpuAddress)
    {
        var pages = flags & MetalDeviceAddressTable.PageCountMask;
        var gpuPage = gpuAddress >> DeviceAddressPaging.PageBits;
        if ((gpuAddress & DeviceAddressPaging.PageOffsetMask) != 0 || gpuPage == 0 || gpuPage + pages > DeviceAddressFlatLayout.MaxGpuPage)
        {
            throw GpuFatal.Fatal(
                $"A guest range cannot stand in the flat device-address table: gpu=0x{gpuAddress:X} first_page=0x{firstPage:X} " +
                $"pages={pages} (SHARPEMU_MSL_FLAT_ADDRESSES=0 takes it).");
        }

        var named = (uint)(flags >> MetalDeviceAddressTable.GranuleShift) & 0x3FFF_FFFFu;
        if ((flags & MetalDeviceAddressTable.UnnamedFlag) != 0)
        {
            DeviceAddressFlatLayout.Fill(leaf, granule, firstPage, pages, gpuPage, feedback.GranuleBit + named, 0);
        }
        else if ((flags & MetalDeviceAddressTable.TrapFlag) != 0)
        {
            if (named + pages > feedback.TrapPages)
            {
                throw GpuFatal.Fatal($"A released range has no bit in the trap map: first={named} pages={pages} map={feedback.TrapPages}.");
            }

            DeviceAddressFlatLayout.Fill(leaf, granule, firstPage, pages, feedback.Shadow ? gpuPage : null,
                (feedback.TrapBit + named) | DeviceAddressFlatLayout.NoteReleased, 1);
        }
        else
        {
            DeviceAddressFlatLayout.Fill(leaf, granule, firstPage, pages, gpuPage, null, 0);
        }
    }

    private void Release(Arena arena)
    {
        MetalBufferLiveness.NoteRelease(arena.Buffer, $"flat device-address table size=0x{arena.Size:X}");
        memory.ReleaseMeshletBuffer(arena.Buffer);
    }
}
