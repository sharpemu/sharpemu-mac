// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.Logging;

public sealed class HostSystemInfoTests
{
    [Theory]
    [InlineData("Apple M4", HostGpuVendor.Apple)]
    [InlineData("Apple M2 Max", HostGpuVendor.Apple)]
    [InlineData("NVIDIA GeForce RTX 4090", HostGpuVendor.Nvidia)]
    [InlineData("AMD Radeon RX 7900 XTX", HostGpuVendor.Amd)]
    [InlineData("Intel(R) Arc(TM) A770", HostGpuVendor.Intel)]
    [InlineData("unknown", HostGpuVendor.Unknown)]
    [InlineData("", HostGpuVendor.Unknown)]
    public void VendorFollowsTheGpuName(string name, HostGpuVendor expected)
    {
        Assert.Equal(expected, HostSystemInfo.VendorOf(name));
    }

    [Theory]
    [InlineData("Apple M4", 4, 6, 10, false, "Apple M4 (4P + 6E cores)")]
    [InlineData("Apple M4", 4, 6, 10, true, "Apple M4 (4P + 6E cores, Rosetta 2)")]
    [InlineData(" Apple M1 Ultra ", 16, 4, 20, false, "Apple M1 Ultra (16P + 4E cores)")]
    [InlineData("Intel(R) Core(TM) i9", 8, 0, 16, false, "Intel(R) Core(TM) i9 (8 cores)")]
    [InlineData("", 0, 0, 10, true, "10 logical processors (Rosetta 2)")]
    [InlineData(null, 0, 0, 8, false, "8 logical processors")]
    public void MacCpuNameCarriesTheClustersAndTranslation(string? brand, int performance, int efficiency,
        int logical, bool translated, string expected)
    {
        Assert.Equal(expected, HostSystemInfo.FormatMacCpuName(brand, performance, efficiency, logical, translated));
    }

    [Theory]
    [InlineData(100u, 50u, 16384u, 1UL << 40, 150L * 16384)]
    [InlineData(0u, 0u, 16384u, 1UL << 40, 0L)]
    [InlineData(100u, 50u, 0u, 1UL << 40, -1L)]
    [InlineData(uint.MaxValue, uint.MaxValue, 16384u, 24UL << 30, 24L << 30)]
    public void MacAvailableMemoryIsFreePlusFileBackedPagesCappedAtTotal(uint free, uint external, uint pageSize,
        ulong total, long expected)
    {
        Assert.Equal(expected, HostSystemInfo.MacAvailableBytes(free, external, pageSize, total));
    }

    [Fact]
    public void MemoryDescriptionUsesMegabytesAndGigabytes()
    {
        Assert.Equal($"{24576:N0} MB ({24d:N1} GB)", HostSystemInfo.DescribeMemory(24UL << 30));
    }

    // These read the real host. They run in the arm64 test host and, with the x64 SDK, under Rosetta 2.
    // The expected name comes from ioreg, not from an assumption about the machine: a Mac names its GPU in the
    // accelerator's "model" ("Apple M4"), a virtual machine (the CI runner) has an accelerator without one and the
    // name is then "unknown".
    [Fact]
    public void OnMacOSTheGpuNameIsTheAcceleratorModel()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var model = AcceleratorModel();
        Assert.Equal(model ?? "unknown", HostSystemInfo.GpuName);
        Assert.Equal(HostSystemInfo.VendorOf(model), HostSystemInfo.GpuVendor);
        Assert.Contains(HostSystemInfo.GpuName, HostSystemInfo.Summary, StringComparison.Ordinal);
        if (!IsVirtualMachine())
        {
            Assert.Equal(HostGpuVendor.Apple, HostSystemInfo.GpuVendor);
        }
    }

    [Fact]
    public void OnMacOSTheCpuNameIsTheBrandString()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var brand = Sysctl("machdep.cpu.brand_string");
        Assert.StartsWith(brand, HostSystemInfo.CpuName, StringComparison.Ordinal);
        Assert.Equal(RuntimeInformationIsTranslated(), HostSystemInfo.CpuName.Contains("Rosetta 2", StringComparison.Ordinal));
    }

    [Fact]
    public void OnMacOSMemoryAvailabilityIsReal()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var memsize = long.Parse(Sysctl("hw.memsize"));
        var memory = HostSystemInfo.GetMemoryAvailability();
        Assert.Equal(memsize, memory.TotalPhysicalBytes);
        Assert.InRange(memory.AvailablePhysicalBytes, 1, memory.TotalPhysicalBytes);
        Assert.Equal(-1, memory.AvailableCommitBytes);
        Assert.Equal(memory.TotalPhysicalBytes, GcFootprint.ReadMemory().TotalPhysicalBytes);
        Assert.Equal(HostSystemInfo.DescribeMemory((ulong)memsize) + ".",
            HostSystemInfo.Summary[(HostSystemInfo.Summary.IndexOf("RAM: ", StringComparison.Ordinal) + 5)..]);
    }

    // The sysctl tool runs natively, so it cannot report this process's translation; an x64 process on an
    // arm64 Mac is translated.
    private static bool RuntimeInformationIsTranslated() =>
        System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture ==
        System.Runtime.InteropServices.Architecture.X64 && Sysctl("hw.optional.arm64") == "1";

    private static string Sysctl(string name) => Run("/usr/sbin/sysctl", "-n", name).Trim();

    private static bool IsVirtualMachine() => Sysctl("kern.hv_vmm_present") == "1";

    // The "model" of the first IOAccelerator service, which is the one HostSystemInfo reads; null when it has none.
    private static string? AcceleratorModel()
    {
        const string Key = "\"model\" = \"";
        var services = 0;
        foreach (var line in Run("/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1").Split('\n'))
        {
            if (line.StartsWith("+-o ", StringComparison.Ordinal) && ++services > 1)
            {
                break;
            }

            var at = line.IndexOf(Key, StringComparison.Ordinal);
            if (at >= 0)
            {
                var value = line[(at + Key.Length)..];
                var name = value[..value.LastIndexOf('"')].Trim();
                return name.Length != 0 ? name : null;
            }
        }

        return null;
    }

    private static string Run(string path, params string[] arguments)
    {
        using var process = Process.Start(new ProcessStartInfo(path, arguments)
        {
            RedirectStandardOutput = true,
            UseShellExecute = false,
        })!;
        var value = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        return value;
    }
}
