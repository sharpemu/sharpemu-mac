// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.Logging;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    // The "[MEM] mapped" line (SHARPEMU_LOG_MEMORY=1): the guest's mappings by the protection it asked for and their kind.
    private static void RegisterMapTelemetry() => MemoryTelemetry.Register("mapped", DescribeMappings);

    private static string DescribeMappings()
    {
        var bytes = new SortedDictionary<(int Protection, char Kind), (ulong Bytes, int Count)>();
        lock (_memoryGate)
        {
            foreach (var region in _mappedRegions.Values)
            {
                if (region.IsReserved)
                {
                    continue;
                }

                var kind = region.IsDirect ? 'd' : region.IsPooled ? 'p' : region.IsFlexible ? 'f' : region.IsJit ? 'j' : 'o';
                bytes.TryGetValue((region.Protection, kind), out var sum);
                bytes[(region.Protection, kind)] = (sum.Bytes + region.Length, sum.Count + 1);
            }
        }

        // Protection bits: 1 CPU read, 2 CPU write, 4 CPU execute, 0x10 GPU read, 0x20 GPU write.
        ulong total = 0, gpu = 0;
        var text = new StringBuilder();
        foreach (var ((protection, kind), (size, count)) in bytes)
        {
            total += size;
            gpu += (protection & (OrbisProtGpuRead | OrbisProtGpuWrite)) != 0 ? size : 0;
            text.Append(CultureInfo.InvariantCulture, $" {kind}0x{protection:X}={size >> 20}MB/{count}");
        }

        return string.Create(CultureInfo.InvariantCulture, $"total_mb={total >> 20} gpu_mb={gpu >> 20}{text}");
    }
}
