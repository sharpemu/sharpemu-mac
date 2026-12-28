// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Microsoft.Win32;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace SharpEmu.Logging;

public readonly record struct HostMemoryAvailability(long AvailableCommitBytes, long AvailablePhysicalBytes, long TotalPhysicalBytes);

/// <summary>Provides best-effort information about the host system.</summary>
public static class HostSystemInfo
{
    private static readonly Lazy<string> CpuNameValue = new(GetCpuName);
    private static readonly Lazy<string> GpuNameValue = new(GetPreferredGpuName);
    private static readonly Lazy<string> MemoryDescriptionValue = new(GetMemoryDescription);

    /// <summary>Host CPU name, or a safe fallback when it cannot be determined.</summary>
    public static string CpuName => CpuNameValue.Value;

    /// <summary>Preferred physical GPU name, or a safe fallback when it cannot be determined.</summary>
    public static string GpuName => GpuNameValue.Value;

    /// <summary>Returns a concise description of the host hardware for diagnostic logs.</summary>
    public static string Summary =>
        $"Host hardware: CPU: {CpuName}; GPU: {GpuName}; RAM: {MemoryDescriptionValue.Value}.";

    /// <summary>
    /// The instruction-set surface the JIT will actually use in this process, plus
    /// the two shape numbers (logical processors, page size) that every later
    /// performance measurement has to be read against.
    ///
    /// This is not a hardware inventory: it is what the runtime reports, which is
    /// the only thing <c>IsSupported</c>-guarded code and the vectorised helpers
    /// react to. The distinction matters on an emulated host — SharpEmu's macOS
    /// build is osx-x64 running under Rosetta 2 on Apple silicon, where the
    /// translator exposes SSE4.2 but no AVX at all, so a 256-bit path that looks
    /// available on paper is dead code there. <c>ProcessArchitecture</c> next to
    /// <c>OSArchitecture</c> makes that translation visible in one line.
    /// </summary>
    public static string RuntimeIsaSummary =>
        "Runtime ISA: " +
        $"process={RuntimeInformation.ProcessArchitecture} os={RuntimeInformation.OSArchitecture}; " +
        $"Sse42={System.Runtime.Intrinsics.X86.Sse42.IsSupported} " +
        $"Avx={System.Runtime.Intrinsics.X86.Avx.IsSupported} " +
        $"Avx2={System.Runtime.Intrinsics.X86.Avx2.IsSupported} " +
        $"AdvSimd={System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported}; " +
        $"Vector128={System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated} " +
        $"Vector256={System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated} " +
        $"Vector512={System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated}; " +
        $"ProcessorCount={Environment.ProcessorCount} " +
        $"PageSize={Environment.SystemPageSize}.";

    private static string GetCpuName()
    {
        if (OperatingSystem.IsMacOS())
        {
            return GetMacCpuName();
        }

        if (!OperatingSystem.IsWindows())
        {
            return $"{Environment.ProcessorCount} logical processors";
        }

        try
        {
            using var key = Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
            if (key?.GetValue("ProcessorNameString") is string name && !string.IsNullOrWhiteSpace(name))
            {
                name = Regex.Replace(
                    name.Trim(),
                    @"\s+\d+-Core Processor$",
                    string.Empty,
                    RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
                return Regex.Replace(
                    name,
                    @"\s+with Radeon Graphics$",
                    string.Empty,
                    RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
            }
        }
        catch (Exception)
        {
            // Hardware information is diagnostic only.
        }

        return $"{Environment.ProcessorCount} logical processors";
    }

    private static string GetPreferredGpuName()
    {
        if (OperatingSystem.IsMacOS())
        {
            return GetMacGpuName();
        }

        if (!OperatingSystem.IsWindows())
        {
            return "unknown";
        }

        try
        {
            var preferredName = "unknown";
            var preferredScore = int.MinValue;
            for (uint index = 0; ; index++)
            {
                var device = new DisplayDevice
                {
                    cb = Marshal.SizeOf<DisplayDevice>(),
                };

                if (!EnumDisplayDevices(null, index, ref device, 0))
                {
                    break;
                }

                var name = device.DeviceString?.Trim();
                var score = ScoreGpu(name);
                if (score > preferredScore)
                {
                    preferredName = name!;
                    preferredScore = score;
                }
            }

            return preferredScore > 0 ? preferredName : "unknown";
        }
        catch (Exception)
        {
            // Hardware information is diagnostic only.
            return "unknown";
        }
    }

    public static HostGpuVendor GpuVendor => VendorOf(GpuName);

    public static HostGpuVendor VendorOf(string? name)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            return HostGpuVendor.Unknown;
        }

        // Apple silicon GPUs report the chip name ("Apple M4", "Apple M2 Max").
        if (name.StartsWith("apple", StringComparison.OrdinalIgnoreCase))
        {
            return HostGpuVendor.Apple;
        }

        if (name.Contains("nvidia", StringComparison.OrdinalIgnoreCase) || name.Contains("geforce", StringComparison.OrdinalIgnoreCase))
        {
            return HostGpuVendor.Nvidia;
        }

        if (name.Contains("amd", StringComparison.OrdinalIgnoreCase) || name.Contains("radeon", StringComparison.OrdinalIgnoreCase))
        {
            return HostGpuVendor.Amd;
        }

        return name.Contains("intel", StringComparison.OrdinalIgnoreCase) ? HostGpuVendor.Intel : HostGpuVendor.Unknown;
    }

    private static int ScoreGpu(string? name)
    {
        if (string.IsNullOrWhiteSpace(name) ||
            name.Contains("virtual", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("remote", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("basic display", StringComparison.OrdinalIgnoreCase))
        {
            return -1;
        }

        if (name.Contains("nvidia", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("geforce", StringComparison.OrdinalIgnoreCase))
        {
            return 3;
        }

        if (name.Contains("amd", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("radeon", StringComparison.OrdinalIgnoreCase))
        {
            return 2;
        }

        return 1;
    }

    // ullAvailPhys includes reclaimable standby pages. ullAvailPageFile is the commit available to this process.
    public static HostMemoryAvailability GetMemoryAvailability()
    {
        if (OperatingSystem.IsWindows())
        {
            try
            {
                var status = new MemoryStatusEx { dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>() };
                if (GlobalMemoryStatusEx(ref status))
                {
                    return new(long.CreateSaturating(status.ullAvailPageFile), long.CreateSaturating(status.ullAvailPhys),
                        long.CreateSaturating(status.ullTotalPhys));
                }
            }
            catch (Exception)
            {
                // The host could not report memory availability.
            }
        }
        else if (OperatingSystem.IsMacOS())
        {
            return GetMacMemoryAvailability();
        }

        return new(-1, -1, -1);
    }

    private static string GetMemoryDescription()
    {
        if (OperatingSystem.IsWindows())
        {
            try
            {
                var status = new MemoryStatusEx
                {
                    dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>(),
                };
                if (GlobalMemoryStatusEx(ref status))
                {
                    return DescribeMemory(status.ullTotalPhys);
                }
            }
            catch (Exception)
            {
                // Hardware information is diagnostic only.
            }
        }
        else if (OperatingSystem.IsMacOS() && MacPhysicalBytes.Value > 0)
        {
            return DescribeMemory(MacPhysicalBytes.Value);
        }

        return "unknown";
    }

    internal static string DescribeMemory(ulong totalBytes)
    {
        var megabytes = totalBytes / (1024 * 1024);
        var gigabytes = totalBytes / (1024d * 1024 * 1024);
        return $"{megabytes:N0} MB ({gigabytes:N1} GB)";
    }

    // macOS. Everything here works from the osx-x64 guest process under Rosetta 2 as well as from the native
    // arm64 GPU host, and none of it creates a Metal device: IOKit names the GPU without opening a GPU context.
    private static readonly Lazy<ulong> MacPhysicalBytes = new(() => ReadSysctlUInt64("hw.memsize"));

    private static string GetMacCpuName()
    {
        try
        {
            return FormatMacCpuName(ReadSysctlString("machdep.cpu.brand_string"),
                ReadSysctlInt32("hw.perflevel0.physicalcpu"), ReadSysctlInt32("hw.perflevel1.physicalcpu"),
                Environment.ProcessorCount, ReadSysctlInt32("sysctl.proc_translated") == 1);
        }
        catch (Exception)
        {
            // Hardware information is diagnostic only.
            return $"{Environment.ProcessorCount} logical processors";
        }
    }

    // perflevel0 is the performance cluster and perflevel1 the efficiency cluster; a host without a second level
    // reports none (0). Rosetta 2 still reports the real chip name, so translation is stated separately.
    internal static string FormatMacCpuName(string? brand, int performanceCores, int efficiencyCores,
        int logicalProcessors, bool translated)
    {
        var name = string.IsNullOrWhiteSpace(brand) ? $"{logicalProcessors} logical processors" : brand.Trim();
        var cores = performanceCores > 0 && efficiencyCores > 0
            ? $"{performanceCores}P + {efficiencyCores}E cores"
            : performanceCores > 0 ? $"{performanceCores} cores" : null;
        var details = translated ? cores is null ? "Rosetta 2" : $"{cores}, Rosetta 2" : cores;
        return details is null ? name : $"{name} ({details})";
    }

    // The IOAccelerator service's "model" is the name MTLDevice.name reports ("Apple M4").
    private static string GetMacGpuName() => ReadMacGpuProperty("model", "unknown", static value =>
    {
        var buffer = new byte[256];
        if (CFGetTypeID(value) != CFStringGetTypeID() || !CFStringGetCString(value, buffer, buffer.Length, CFStringEncodingUtf8))
        {
            return "unknown";
        }

        var name = System.Text.Encoding.UTF8.GetString(buffer, 0, Math.Max(0, Array.IndexOf(buffer, (byte)0))).Trim();
        return name.Length != 0 ? name : "unknown";
    });

    /// <summary>The cores of this Mac's GPU, which Metal has no call for; 0 when the system does not say.</summary>
    public static int MacGpuCoreCount => MacGpuCores.Value;

    private static readonly Lazy<int> MacGpuCores = new(static () => !OperatingSystem.IsMacOS() ? 0
        : ReadMacGpuProperty("gpu-core-count", 0, static value =>
            CFGetTypeID(value) == CFNumberGetTypeID() && CFNumberGetValue(value, CFNumberSInt32Type, out var cores) ? Math.Max(cores, 0) : 0));

    // A property of the IOAccelerator service, or `missing` when there is none.
    private static T ReadMacGpuProperty<T>(string property, T missing, Func<nint, T> read)
    {
        uint service = 0;
        nint key = 0;
        nint value = 0;
        try
        {
            var matching = IOServiceMatching("IOAccelerator");
            if (matching == 0)
            {
                return missing;
            }

            // IOServiceGetMatchingService consumes the matching dictionary.
            service = IOServiceGetMatchingService(0, matching);
            key = CFStringCreateWithCString(0, property, CFStringEncodingUtf8);
            if (service == 0 || key == 0)
            {
                return missing;
            }

            value = IORegistryEntryCreateCFProperty(service, key, 0, 0);
            return value == 0 ? missing : read(value);
        }
        catch (Exception)
        {
            // The caller says what it does without it.
            return missing;
        }
        finally
        {
            if (value != 0) CFRelease(value);
            if (key != 0) CFRelease(key);
            if (service != 0) IOObjectRelease(service);
        }
    }

    // "Available" means what upstream reads elsewhere: memory the kernel can hand out without paging anything out
    // (Windows ullAvailPhys = free + standby, Linux MemAvailable = free + reclaimable page cache). On macOS that is
    // free pages (which include speculative ones) plus file-backed pages; anonymous inactive pages are left out
    // because reclaiming them needs the compressor or swap. It is the same reading MetalHostMemory uses for the
    // GPU host's image budget. macOS has no commit limit (swap grows on demand), so commit is not reported (-1).
    private static HostMemoryAvailability GetMacMemoryAvailability()
    {
        try
        {
            var total = MacPhysicalBytes.Value;
            if (total == 0)
            {
                return new(-1, -1, -1);
            }

            var host = mach_host_self();
            var statistics = default(VmStatistics64);
            var count = HostVmInfo64Count;
            var available = -1L;
            if (host_page_size(host, out var pageSize) == 0 &&
                host_statistics64(host, HostVmInfo64, ref statistics, ref count) == 0)
            {
                available = MacAvailableBytes(statistics.FreeCount, statistics.ExternalPageCount, pageSize, total);
            }

            return new(-1, available, long.CreateSaturating(total));
        }
        catch (Exception)
        {
            // The host could not report memory availability.
            return new(-1, -1, -1);
        }
    }

    // vm_statistics64 counts kernel pages (16 KiB on Apple silicon) in both architectures; host_page_size reports
    // that size, while vm_page_size reads 4 KiB in a Rosetta 2 process.
    internal static long MacAvailableBytes(uint freePages, uint externalPages, nuint pageSize, ulong totalBytes)
    {
        if (pageSize == 0)
        {
            return -1;
        }

        var bytes = ((ulong)freePages + externalPages) * pageSize;
        return long.CreateSaturating(Math.Min(bytes, totalBytes));
    }

    private static ulong ReadSysctlUInt64(string name)
    {
        ulong value = 0;
        var size = (nuint)sizeof(ulong);
        return sysctlbyname(name, ref value, ref size, 0, 0) == 0 && size == sizeof(ulong) ? value : 0;
    }

    private static int ReadSysctlInt32(string name)
    {
        var value = 0;
        var size = (nuint)sizeof(int);
        return sysctlbyname(name, ref value, ref size, 0, 0) == 0 && size == sizeof(int) ? value : 0;
    }

    private static string? ReadSysctlString(string name)
    {
        nuint size = 0;
        if (sysctlbyname(name, null, ref size, 0, 0) != 0 || size == 0 || size > 4096)
        {
            return null;
        }

        var buffer = new byte[size];
        if (sysctlbyname(name, buffer, ref size, 0, 0) != 0)
        {
            return null;
        }

        var length = Array.IndexOf(buffer, (byte)0, 0, (int)size);
        return System.Text.Encoding.UTF8.GetString(buffer, 0, length < 0 ? (int)size : length);
    }

    private const string LibSystem = "/usr/lib/libSystem.B.dylib";
    private const string IOKit = "/System/Library/Frameworks/IOKit.framework/IOKit";
    private const string CoreFoundation = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
    private const uint CFStringEncodingUtf8 = 0x08000100;
    private const nint CFNumberSInt32Type = 3;
    private const int HostVmInfo64 = 4;
    private const int HostVmInfo64Count = 38;

    [StructLayout(LayoutKind.Sequential)]
    private struct VmStatistics64
    {
        public uint FreeCount;
        public uint ActiveCount;
        public uint InactiveCount;
        public uint WireCount;
        public ulong ZeroFillCount;
        public ulong Reactivations;
        public ulong Pageins;
        public ulong Pageouts;
        public ulong Faults;
        public ulong CowFaults;
        public ulong Lookups;
        public ulong Hits;
        public ulong Purges;
        public uint PurgeableCount;
        public uint SpeculativeCount;
        public ulong Decompressions;
        public ulong Compressions;
        public ulong Swapins;
        public ulong Swapouts;
        public uint CompressorPageCount;
        public uint ThrottledCount;
        public uint ExternalPageCount;
        public uint InternalPageCount;
        public ulong TotalUncompressedPagesInCompressor;
    }

    [DllImport(LibSystem, EntryPoint = "sysctlbyname")]
    private static extern int sysctlbyname([MarshalAs(UnmanagedType.LPUTF8Str)] string name, ref ulong oldValue, ref nuint oldSize, nint newValue, nuint newSize);

    [DllImport(LibSystem, EntryPoint = "sysctlbyname")]
    private static extern int sysctlbyname([MarshalAs(UnmanagedType.LPUTF8Str)] string name, ref int oldValue, ref nuint oldSize, nint newValue, nuint newSize);

    [DllImport(LibSystem, EntryPoint = "sysctlbyname")]
    private static extern int sysctlbyname([MarshalAs(UnmanagedType.LPUTF8Str)] string name, byte[]? oldValue, ref nuint oldSize, nint newValue, nuint newSize);

    [DllImport(LibSystem)]
    private static extern uint mach_host_self();

    [DllImport(LibSystem)]
    private static extern int host_page_size(uint host, out nuint pageSize);

    [DllImport(LibSystem)]
    private static extern int host_statistics64(uint host, int flavor, ref VmStatistics64 info, ref int count);

    [DllImport(IOKit)]
    private static extern nint IOServiceMatching([MarshalAs(UnmanagedType.LPUTF8Str)] string name);

    [DllImport(IOKit)]
    private static extern uint IOServiceGetMatchingService(uint mainPort, nint matching);

    [DllImport(IOKit)]
    private static extern nint IORegistryEntryCreateCFProperty(uint entry, nint key, nint allocator, uint options);

    [DllImport(IOKit)]
    private static extern int IOObjectRelease(uint entry);

    [DllImport(CoreFoundation)]
    private static extern nint CFStringCreateWithCString(nint allocator, [MarshalAs(UnmanagedType.LPUTF8Str)] string value, uint encoding);

    [DllImport(CoreFoundation)]
    private static extern nuint CFGetTypeID(nint value);

    [DllImport(CoreFoundation)]
    private static extern nuint CFStringGetTypeID();

    [DllImport(CoreFoundation)]
    [return: MarshalAs(UnmanagedType.U1)]
    private static extern bool CFStringGetCString(nint value, byte[] buffer, nint bufferSize, uint encoding);

    [DllImport(CoreFoundation)]
    private static extern nuint CFNumberGetTypeID();

    [DllImport(CoreFoundation)]
    [return: MarshalAs(UnmanagedType.U1)]
    private static extern bool CFNumberGetValue(nint number, nint type, out int value);

    [DllImport(CoreFoundation)]
    private static extern void CFRelease(nint value);

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DisplayDevice
    {
        public int cb;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)]
        public string? DeviceName;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string? DeviceString;
        public int StateFlags;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string? DeviceId;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string? DeviceKey;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MemoryStatusEx
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumDisplayDevices(string? deviceName, uint deviceNum, ref DisplayDevice displayDevice, uint flags);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);
}

public enum HostGpuVendor
{
    Unknown,
    Nvidia,
    Amd,
    Intel,
    Apple,
}
