// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    /// <summary>The mappings no shader store can reach, for a recording (<see cref="AdoptMappingsForReplay"/> takes them).</summary>
    internal static List<(ulong Address, ulong Size)> RangesTheGpuMayNotWrite()
    {
        lock (_memoryGate)
        {
            return [.. _mappedRegions.Values.Where(static region => !region.IsReserved && (region.Protection & OrbisProtGpuWrite) == 0)
                .Select(static region => (region.Address, region.Length))];
        }
    }

    /// <summary>
    /// The mapping table of a process that runs no title (the frame replay, docs/macos/frame-replay.md): one entry per recorded
    /// view, writable for the GPU but for <paramref name="outOfReach"/> (what the recording's kernel said no shader store can
    /// reach). A recording does not say more of a mapping, so it stands as flexible memory. The views do not overlap.
    /// </summary>
    internal static void AdoptMappingsForReplay(
        IGuestBackedSpace owner, IEnumerable<(ulong Address, ulong Size, ulong Offset)> views, IReadOnlyList<(ulong Address, ulong Size)> outOfReach)
    {
        const int all = OrbisProtCpuReadWrite | OrbisProtGpuRead | OrbisProtGpuWrite;
        var closed = outOfReach.OrderBy(static range => range.Address).ToArray();
        lock (_memoryGate)
        {
            if (_backingOwner is not null && !ReferenceEquals(_backingOwner, owner))
            {
                throw new InvalidOperationException("Another title's memory is still active.");
            }

            _backingOwner = owner;
            _mappedRegions.Clear();
            foreach (var (address, size, offset) in views)
            {
                // Cut where a closed range begins or ends.
                var cuts = new SortedSet<ulong> { address, address + size };
                foreach (var range in closed)
                {
                    if (range.Address < address + size && address < range.Address + range.Size)
                    {
                        cuts.Add(Math.Max(address, range.Address));
                        cuts.Add(Math.Min(address + size, range.Address + range.Size));
                    }
                }

                var from = address;
                foreach (var to in cuts.Skip(1))
                {
                    var reachable = !Array.Exists(closed, range => range.Address <= from && to <= range.Address + range.Size);
                    _mappedRegions[from] = new MappedRegion(from, to - from, reachable ? all : all & ~OrbisProtGpuWrite, IsFlexible: true,
                        IsDirect: false, DirectStart: 0, BackingOffset: offset + (from - address));
                    from = to;
                }
            }
        }
    }
}
