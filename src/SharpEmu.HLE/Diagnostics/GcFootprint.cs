// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Logging;

namespace SharpEmu.HLE.Diagnostics;

public static class GcFootprint
{
    private static readonly Lazy<bool> SmallAtCreation = new(() => Constrained(ReadMemory()));

    public static bool UseCompactBuffers => SmallAtCreation.Value;

    internal const long SmallHostBytes = 16L << 30;
    private const long LowAvailableBytes = 2L << 30;

    internal static bool Constrained(HostMemoryAvailability memory) =>
        memory.TotalPhysicalBytes is > 0 and <= SmallHostBytes ||
        memory.AvailablePhysicalBytes is >= 0 and <= LowAvailableBytes;

    // Windows: GlobalMemoryStatusEx. macOS: hw.memsize and host_statistics64 free + file-backed pages
    // (HostSystemInfo). Only the decision reads it there; ChildDefaults stays unused on macOS, whose GC settings come
    // from the bundle's LSEnvironment and GpuProcessLauncher (the gen0 cap of Defaults is set in both).
    public static HostMemoryAvailability ReadMemory()
    {
        if (!OperatingSystem.IsLinux()) return HostSystemInfo.GetMemoryAvailability();
        try
        {
            long total = -1, available = -1;
            foreach (var line in File.ReadLines("/proc/meminfo"))
            {
                var colon = line.IndexOf(':');
                if (colon < 0 || line[..colon] is not ("MemAvailable" or "MemTotal")) continue;
                var value = line.AsSpan(colon + 1).Trim();
                if (!value.EndsWith("kB") || !long.TryParse(value[..^2].Trim(), out var kib) ||
                    kib < 0 || kib > long.MaxValue / 1024) continue;
                if (line.StartsWith("MemTotal:")) total = kib * 1024;
                else available = kib * 1024;
                if (total >= 0 && available >= 0) break;
            }
            return new(-1, available, total);
        }
        catch (IOException) { return new(-1, -1, -1); }
        catch (UnauthorizedAccessException) { return new(-1, -1, -1); }
    }

    // Install only missing defaults before child creation. The GUI restores exactly these names.
    public static IEnumerable<KeyValuePair<string, string>> ChildDefaults()
    {
        var compact = Constrained(ReadMemory());
        return MissingDefaults(compact, Environment.GetEnvironmentVariable);
    }

    internal static IEnumerable<KeyValuePair<string, string>> MissingDefaults(bool compact, Func<string, string?> get)
    {
        foreach (var (suffix, value) in Defaults(compact))
        {
            var key = "DOTNET_" + suffix;
            if (get(key) is null && get("COMPlus_" + suffix) is null)
                yield return new(key, value);
        }
    }

    private static IEnumerable<(string, string)> Defaults(bool compact)
    {
        // CoreCLR reads these hexadecimal values at startup. gen0size is the minimum budget per heap. Names are matched
        // case-sensitively outside Windows: the runtime reads GCgen0size but GCGen0MaxBudget (GCgen0MaxBudget is ignored).
        yield return ("GCgen0size", "4000000");
        yield return ("GCGen0MaxBudget", "4000000");
        // Without GC regions (macOS) a heap keeps this budget too committed behind its last object after a compaction.
        yield return ("GCGen1MaxBudget", "4000000");
        if (compact) yield return ("GCConserveMemory", "5");
    }
}
