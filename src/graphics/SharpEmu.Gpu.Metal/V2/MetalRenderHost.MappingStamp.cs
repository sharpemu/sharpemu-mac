// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What the GPU worker resolved against the guest's mapping stands while the mapping is the one it was resolved under
/// (SHARPEMU_METAL_V2_MAPPING_STAMP). The guest memory publishes its views as an object that never changes: every map and
/// unmap publishes another one, and none is ever published again (IGuestBackedSpace.BackingAliasSnapshot). A change of
/// protection publishes none and needs none: neither a range's alias nor whether it is mapped depends on its protection,
/// so the stamp says nothing about access rights. So two reads of the same object give the same answer for the same range,
/// and one comparison replaces the walk over a range's 64 KiB views, thousands of them for the arenas a game binds whole.
/// The host gives each object it meets a number, so what is stamped keeps no replaced object alive. A memory that
/// publishes nothing has the number 0, which stamps nothing. The worker's alone: no locks.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private const int MappedRangeSlots = 8192;

    private struct MappedRange
    {
        public ulong Address;
        public ulong Size;
        public long Mapping;
    }

    private object? _mappingSnapshot;
    private long _mappingNow;
    private long _mappingsMet;

    // Ranges found mapped whole, one per slot. Only that answer is kept, and only when the published views gave it.
    private readonly MappedRange[] _mappedRanges = new MappedRange[MappedRangeSlots];
    private long _mappedStand, _mappedAsked;

    // The number of the mapping published now. Read before the range is resolved: a mapping published meanwhile leaves the
    // answer stamped with the number before it, which never comes back.
    private long MappingNow()
    {
        var snapshot = _backing.BackingAliasSnapshot;
        return ReferenceEquals(snapshot, _mappingSnapshot) ? _mappingNow : MeetMapping(snapshot);
    }

    private long MeetMapping(object? snapshot)
    {
        _mappingSnapshot = snapshot;
        return _mappingNow = snapshot is null ? 0 : ++_mappingsMet;
    }

    // ICpuMemory.CanRead for a range that is nearly always mapped whole. Other threads ask the memory itself.
    private bool IsMappedWhole(ulong address, ulong size)
    {
        if (LiveSwitches.MappingStamp.Value == 0 || !_relay.IsGpuQueueThread || !ReferenceEquals(_memory, _backing))
        {
            return _memory.CanRead(address, size);
        }

        var mapping = MappingNow();
        ref var slot = ref _mappedRanges[(int)(((address ^ (size << 20)) * 0x9E3779B97F4A7C15UL) >> 51)];
        if (slot.Mapping == mapping && mapping != 0 && slot.Address == address && slot.Size == size)
        {
            _mappedStand++;
            if (LiveSwitches.MappingStamp.Value == 2 && !_memory.CanRead(address, size) && MappingNow() == mapping)
            {
                throw Fatal($"A range found mapped whole is not, under the same mapping: address=0x{address:X16} size=0x{size:X}.");
            }

            return true;
        }

        _mappedAsked++;
        // One span of the backing: every byte is in a published view, which is what makes it readable. A range whose views
        // are scattered, or that is not backed, is asked about in full each time.
        if (mapping != 0 && size != 0 && size <= ulong.MaxValue - address && _backing.TryResolveBackingAliasSpan(address, size, out _))
        {
            slot = new MappedRange { Address = address, Size = size, Mapping = mapping };
            return true;
        }

        return _memory.CanRead(address, size);
    }

    /// <summary>Ranges the worker asked about that an earlier answer stood for, and those asked of the memory.</summary>
    internal (long Stand, long Asked) MappedRangeCounts => (_mappedStand, _mappedAsked);

    private string TakeMappedRangeCounters()
    {
        var text = $"mapped_ranges=(stand={_mappedStand},asked={_mappedAsked},mappings={_mappingsMet})";
        _mappedStand = _mappedAsked = 0;
        return text;
    }
}
