// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelPosixCompatExports
{
    private const int Eperm = 1;
    private const int Enoent = 2;
    private const int Esrch = 3;
    private const int Enomem = 12;
    private const int GuestPageSize = 0x4000;

    private static readonly Dictionary<int, long> SysconfConstants = new()
    {
        [4] = 1023, [6] = 1, [7] = -1, [8] = 200112, [9] = 99, [10] = 2048, [11] = 99, [12] = 1000, [13] = 0, [14] = 32,
        [15] = 2048, [16] = 255, [17] = 199212, [18] = 200112, [19] = -1, [20] = 1, [21] = -1, [22] = 200112,
        [23] = -1, [24] = -1, [25] = 200112, [28] = 200112, [29] = 200112, [30] = -1, [31] = 200112, [32] = 200112,
        [33] = 200112, [34] = -1, [35] = 200112, [36] = 200112, [37] = 200112, [38] = 200112, [39] = 200112,
        [40] = -1, [41] = 200112, [42] = 16, [43] = 1024, [44] = 0, [45] = 2147483647, [46] = -1, [48] = 62,
        [49] = 30, [50] = 2147483647, [51] = 128, [52] = 32, [56] = 1024, [59] = -1, [60] = -1, [61] = -1, [62] = -1,
        [63] = -1, [64] = -1, [65] = 200112, [66] = 200112, [67] = -1, [68] = 200112, [72] = 255, [73] = 33,
        [74] = 200112, [75] = 64, [76] = 200112, [77] = 1, [78] = 1, [79] = 200112, [80] = 200112, [81] = -1,
        [82] = 200112, [83] = 200112, [84] = 200112, [85] = 4, [86] = 256, [87] = 200112, [88] = 200112,
        [89] = 200112, [90] = -1, [91] = -1, [93] = 16384, [94] = -1, [95] = 200112, [96] = 200112, [97] = -1,
        [101] = 255, [102] = -1, [103] = -1, [104] = -1, [105] = 1, [106] = -1, [107] = 64, [108] = -1, [109] = -1,
        [110] = -1, [111] = -1, [112] = -1, [113] = -1, [114] = -1, [115] = -1, [118] = 200112, [119] = 200112,
        [120] = 32, [122] = 8,
    };

    private static readonly ConcurrentDictionary<int, byte> _reportedSysconfNames = new();

    [SysAbiExport(Nid = "mkawd0NA9ts", ExportName = "sysconf", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int Sysconf(CpuContext ctx)
    {
        var name = unchecked((int)ctx[CpuRegister.Rdi]);
        if (name == 27)
        {
            return PosixFailure(ctx, Enoent);
        }

        if (name is 2 or 5 or 26)
        {
            if (_reportedSysconfNames.TryAdd(name, 0))
            {
                Console.Error.WriteLine($"[LOADER][WARN] sysconf: name {name} depends on resource limits that are not emulated; returning EINVAL.");
            }

            return PosixFailure(ctx, Einval);
        }

        long? result = name switch
        {
            1 => 262144,
            3 => 128,
            47 => GuestPageSize,
            57 or 58 => Environment.ProcessorCount,
            121 => GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / GuestPageSize,
            _ => SysconfConstants.TryGetValue(name, out var constant) ? constant : null,
        };

        return result is { } value ? ReturnPosix(ctx, value) : PosixFailure(ctx, Einval);
    }
}
