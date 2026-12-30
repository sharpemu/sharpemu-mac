// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.FrameState;

namespace SharpEmu.FrameReplay;

/// <summary>
/// The memory of the recorded guest in this process: the backing object with the recorded pages, the views at the guest's addresses,
/// and the spans the GPU's memory manager knew. Stores go the way the guest's go.
/// </summary>
internal sealed unsafe class ReplayGuest
{
    private const ulong Page = TrackerLayout.PageBytes;

    private readonly string _pages;
    private readonly ulong _backingBytes;
    private readonly byte* _backing;
    private readonly FrameView[] _firstViews;
    private readonly (ulong Address, ulong Size, uint Protection)[] _firstSpans;
    private List<FrameView> _views;
    private bool _mappingsMoved;

    public ReplayGuest(string folder, FrameRecordingHeader header, FrameState state)
    {
        _pages = Path.Combine(folder, FrameRecordingFiles.Pages);
        _backingBytes = header.BackingBytes;
        Memory = new PhysicalVirtualMemory(viewHost: HostViewMemory.Create(), backingBytes: header.BackingBytes, preReserveGuestAddressSpace: true);
        var (alias, size) = Memory.BackingAliasRange;
        if (alias == 0 || size < header.BackingBytes)
        {
            throw new InvalidOperationException($"Guest memory of 0x{header.BackingBytes:X} bytes could not be made (0x{size:X} bytes are there).");
        }

        _backing = (byte*)alias;
        FramePages.Load(_pages, _backing, header.BackingBytes);
        _firstViews = [.. state.Views.OrderBy(static view => view.Address)];
        _firstSpans = [.. state.Spans];
        _views = [];
        Gpu = new GuestGpuMemory(Memory);
        foreach (var view in _firstViews)
        {
            Map(view);
        }

        _views = [.. _firstViews];
        foreach (var range in state.ResidencyRanges)
        {
            var wire = System.Runtime.InteropServices.MemoryMarshal.Read<FrameResidencyRange>(range);
            _ranges.Add(wire);
        }

        GuestGpuMemoryHook.Attach(Gpu);
        foreach (var range in _ranges)
        {
            FrameReplayGuest.AdoptResidencyRange(range.Id, range.Address, range.Size, range.LazilyBacked != 0);
        }

        OutOfReach = FindOutOfReach(state);
        FrameReplayGuest.AdoptMappings(Memory, _views.Select(static view => (view.Address, view.Size, view.Offset)), OutOfReach);
        foreach (var (address, bytes, protection) in _firstSpans)
        {
            Gpu.Register(address, bytes, (GuestPageProtection)protection);
        }

        // What the title's memory manager maps for the GPU has its buffers before anything names it (AmprExports.Amm.cs).
        foreach (var range in _ranges)
        {
            foreach (var (address, bytes, _) in range.Id == FrameReplayGuest.AmmArea ? _firstSpans : [])
            {
                if (address >= range.Address && address + bytes <= range.Address + range.Size)
                {
                    Gpu.EnsureGpuCoverage(address, bytes);
                }
            }
        }
    }

    private readonly List<FrameResidencyRange> _ranges = [];

    public PhysicalVirtualMemory Memory { get; }

    public GuestGpuMemory Gpu { get; }

    public byte* Backing => _backing;

    public IReadOnlyList<FrameView> Views => _views;

    /// <summary>What the recording's kernel said no shader store can reach.</summary>
    public IReadOnlyList<(ulong Address, ulong Size)> OutOfReach { get; }

    /// <summary>Guest stores that found their page watched, and those the guest itself had no right to (a system call's).</summary>
    public long Faults { get; private set; }

    public long SystemStores { get; private set; }

    private static List<(ulong Address, ulong Size)> FindOutOfReach(FrameState state)
    {
        var never = new HashSet<(ulong, ulong)>();
        var sometimes = new HashSet<(ulong, ulong)>();
        foreach (var (opcode, question, answer) in state.Answers)
        {
            if ((FrameAnswerKind)opcode == FrameAnswerKind.MayGpuWriteSince)
            {
                var asked = System.Runtime.InteropServices.MemoryMarshal.Read<FrameWriteReach>(question);
                _ = (System.Runtime.InteropServices.MemoryMarshal.Read<long>(answer) == 0 ? never : sometimes).Add((asked.Address, asked.Size));
            }
        }

        never.ExceptWith(sometimes);
        return [.. never];
    }

    private void Map(in FrameView view)
    {
        if (!Memory.TryMapBacked(view.Address, view.Size, view.Offset, GuestPageProtection.Read | GuestPageProtection.Write, out var failure))
        {
            throw new InvalidOperationException($"0x{view.Address:X}+0x{view.Size:X} could not be mapped at 0x{view.Offset:X} of guest memory: {failure}.");
        }
    }

    public byte* Host(ulong address, out ulong contiguous)
    {
        var (low, high) = (0, _views.Count);
        while (low < high)
        {
            var middle = (low + high) / 2;
            (low, high) = _views[middle].Address <= address ? (middle + 1, high) : (low, middle);
        }

        if (low == 0 || _views[low - 1] is var view && address >= view.End)
        {
            throw new InvalidDataException($"The recording stores to 0x{address:X}, which it does not map: it is not complete.");
        }

        contiguous = view.End - address;
        return _backing + view.Offset + (address - view.Address);
    }

    /// <summary>As the guest stores: a watched page is let go first, as its fault would do it.</summary>
    public void Store(ulong address, ReadOnlySpan<byte> bytes)
    {
        while (!bytes.IsEmpty)
        {
            var host = Host(address, out var contiguous);
            var length = Math.Min(Math.Min((ulong)bytes.Length, contiguous), Page - (address & (Page - 1)));
            var landed = false;
            for (var tries = 0; !Gpu.Pages.Allows(address, FaultKind.Write); tries++)
            {
                if (tries == 0)
                {
                    Faults++;
                }

                if (tries == 1000)
                {
                    throw new InvalidOperationException($"The GPU side does not let the guest store to 0x{address:X}.");
                }

                if (!Gpu.TryResolveFault(FaultKind.Write, address))
                {
                    // Not the guest's to write: what the recording has here is a store the system made for it.
                    SystemStore(address, bytes[..(int)length]);
                    SystemStores++;
                    landed = true;
                    break;
                }
            }

            if (!landed)
            {
                bytes[..(int)length].CopyTo(new Span<byte>(host, (int)length));
                Interlocked.MemoryBarrier();
                if (!Gpu.Pages.Allows(address, FaultKind.Write))
                {
                    // Watched again between the look and the store: a guest's store would have faulted once more.
                    Gpu.MarkCpuWriteLanded(address, length);
                }
            }

            address += length;
            bytes = bytes[(int)length..];
        }
    }

    private void SystemStore(ulong address, ReadOnlySpan<byte> bytes)
    {
        if (!Memory.TryWrite(address, bytes))
        {
            throw new InvalidOperationException($"0x{bytes.Length:X} bytes at 0x{address:X} could not be stored: {Memory.DescribeAddressForDiagnostics(address)}.");
        }
    }

    // ---- mappings that change while the frames run ----

    public void ChangeView(bool map, in FrameView change)
    {
        var view = change;
        _mappingsMoved = true;
        Gpu.RunMappingChange(() =>
        {
            Unmap(view.Address, view.Size);
            if (map)
            {
                Map(view);
                _views.Add(view);
                _views.Sort(static (one, other) => one.Address.CompareTo(other.Address));
            }
        });
        FrameReplayGuest.AdoptMappings(Memory, _views.Select(static entry => (entry.Address, entry.Size, entry.Offset)), OutOfReach);
    }

    public void ChangeSpan(FrameSpanChange change, ulong address, ulong size, uint protection)
    {
        _mappingsMoved = true;
        switch (change)
        {
            case FrameSpanChange.Register:
                Gpu.Register(address, size, (GuestPageProtection)protection);
                break;
            case FrameSpanChange.Protect:
                _ = Gpu.NoteProtected(address, size, (GuestPageProtection)protection);
                break;
            case FrameSpanChange.Unregister:
                Gpu.Unregister(address, size);
                break;
            default:
                throw new InvalidDataException($"The recording has a change {change} of a span.");
        }
    }

    // What is mapped of the range goes; views it cuts keep the rest.
    private void Unmap(ulong address, ulong size)
    {
        var end = address + size;
        for (var index = _views.Count - 1; index >= 0; index--)
        {
            var view = _views[index];
            if (view.End <= address || view.Address >= end)
            {
                continue;
            }

            var (from, to) = (Math.Max(view.Address, address), Math.Min(view.End, end));
            if (!Memory.TryUnmapBacked(from, to - from))
            {
                throw new InvalidOperationException($"0x{from:X}+0x{to - from:X} could not be unmapped.");
            }

            _views.RemoveAt(index);
            if (to < view.End)
            {
                _views.Insert(index, new FrameView(to, view.End - to, view.Offset + (to - view.Address), view.Protection));
            }

            if (view.Address < from)
            {
                _views.Insert(index, view with { Size = from - view.Address });
            }
        }
    }

    /// <summary>
    /// Back to the first frame: mappings and all of guest memory, what the GPU wrote too. A title keeps lists, counters and last
    /// frame's results there that only the GPU writes; with those of the last frame, the first would be another one. The GPU must
    /// have nothing to do. Pages that are as they were are left alone.
    /// </summary>
    public void Rewind()
    {
        if (_mappingsMoved)
        {
            RewindMappings();
        }

        // The recording has no page that was zero.
        var recorded = new ConcurrentDictionary<ulong, ulong[]>();
        using var changed = new BlockingCollection<(ulong Offset, byte[] Bytes)>(64);
        var compare = Task.Run(() =>
        {
            try
            {
                FramePages.Read(_pages, _backingBytes, (block, mask, pages) =>
                {
                    recorded[block] = mask;
                    var (first, start, at) = (-1, 0, 0);
                    for (var page = 0; page <= FramePages.BlockPages; page++)
                    {
                        var holds = page < FramePages.BlockPages && FramePages.Holds(mask, page);
                        var differs = holds &&
                            !pages.Slice(at, FramePages.PageBytes).SequenceEqual(new ReadOnlySpan<byte>(_backing + block + (ulong)(page * FramePages.PageBytes), FramePages.PageBytes));
                        if (differs && first < 0)
                        {
                            (first, start) = (page, at);
                        }
                        else if (!differs && first >= 0)
                        {
                            changed.Add((block + (ulong)(first * FramePages.PageBytes), pages[start..at].ToArray()));
                            first = -1;
                        }

                        at += holds ? FramePages.PageBytes : 0;
                    }
                });
            }
            finally
            {
                changed.CompleteAdding();
            }
        });
        var views = _views.OrderBy(static view => view.Offset).ToArray();
        var longest = views.Select(static view => view.Size).DefaultIfEmpty().Max();
        foreach (var (offset, bytes) in changed.GetConsumingEnumerable())
        {
            Put(views, longest, offset, bytes);
        }

        compare.GetAwaiter().GetResult();
        var zero = new byte[FramePages.PageBytes];
        foreach (var view in views)
        {
            for (var block = view.Offset / FramePages.BlockBytes * FramePages.BlockBytes; block < view.Offset + view.Size; block += FramePages.BlockBytes)
            {
                var from = Math.Max(block, view.Offset);
                var pages = (int)((Math.Min(block + FramePages.BlockBytes, view.Offset + view.Size) - from) / FramePages.PageBytes);
                var mask = recorded.GetValueOrDefault(block);
                var present = HostPages.Present(_backing + from, pages * FramePages.PageBytes);
                for (var page = 0; page < pages; page++)
                {
                    var offset = from + (ulong)(page * FramePages.PageBytes);
                    if (present[page] && (mask is null || !FramePages.Holds(mask, (int)((offset - block) / FramePages.PageBytes))) &&
                        new ReadOnlySpan<byte>(_backing + offset, FramePages.PageBytes).ContainsAnyExcept((byte)0))
                    {
                        Put(views, longest, offset, zero);
                    }
                }
            }
        }
    }

    // Offsets are into the backing. A piece may be mapped at several addresses, and the GPU side may keep something of each.
    private void Put(FrameView[] views, ulong longest, ulong offset, ReadOnlySpan<byte> bytes)
    {
        while (!bytes.IsEmpty)
        {
            var (low, high) = (0, views.Length);
            while (low < high)
            {
                var middle = (low + high) / 2;
                (low, high) = views[middle].Offset <= offset ? (middle + 1, high) : (low, middle);
            }

            // Up to where the same views show it.
            var length = low < views.Length ? Math.Min((ulong)bytes.Length, views[low].Offset - offset) : (ulong)bytes.Length;
            var shown = new List<FrameView>();
            for (var index = low - 1; index >= 0 && views[index].Offset + longest > offset; index--)
            {
                if (views[index].Offset + views[index].Size > offset)
                {
                    shown.Add(views[index]);
                    length = Math.Min(length, views[index].Offset + views[index].Size - offset);
                }
            }

            foreach (var view in shown)
            {
                SystemStore(view.Address + (offset - view.Offset), bytes[..(int)length]);
            }

            if (shown.Count == 0)
            {
                bytes[..(int)length].CopyTo(new Span<byte>(_backing + offset, (int)length));
            }

            offset += length;
            bytes = bytes[(int)length..];
        }
    }

    private void RewindMappings()
    {
        Gpu.RunMappingChange(() =>
        {
            var spans = new List<GuestSpan>();
            Gpu.ForEachSpan((address, size) => spans.Add(new GuestSpan(address, size)));
            Gpu.Unregister(spans);
            foreach (var view in _views.ToArray())
            {
                if (!Array.Exists(_firstViews, first => first == view))
                {
                    Unmap(view.Address, view.Size);
                }
            }

            var kept = _views.ToHashSet();
            foreach (var view in _firstViews)
            {
                if (!kept.Contains(view))
                {
                    Map(view);
                }
            }
        });
        _views = [.. _firstViews];
        FrameReplayGuest.AdoptMappings(Memory, _views.Select(static view => (view.Address, view.Size, view.Offset)), OutOfReach);
        foreach (var (address, size, protection) in _firstSpans)
        {
            Gpu.Register(address, size, (GuestPageProtection)protection);
        }

        _mappingsMoved = false;
    }

    /// <summary>One number for all of guest memory, by the order of the backing: equal memory, equal number.</summary>
    /// <param name="pages">Gets every page's address and its own number (scripts/macos/replay-memory.py), where given.</param>
    public ulong Hash(BinaryWriter? pages)
    {
        ulong hash = 0;
        foreach (var view in _views.OrderBy(static view => view.Offset).ThenBy(static view => view.Address))
        {
            for (var at = 0UL; at + FramePages.PageBytes <= view.Size; at += FramePages.PageBytes)
            {
                var host = _backing + view.Offset + at;
                var page = HostPages.IsPresent(host) ? FramePages.Hash(new ReadOnlySpan<byte>(host, FramePages.PageBytes)) : 0;
                hash = System.Numerics.BitOperations.RotateLeft((hash ^ page) * 0x9FB21C651E98DF25, 27);
                pages?.Write(view.Address + at);
                pages?.Write(page);
            }
        }

        return hash;
    }
}
