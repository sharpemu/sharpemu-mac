// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests;

public sealed class GcFootprintTests
{
    [Theory]
    [InlineData(16, 8, true)]
    [InlineData(32, 2, true)]
    [InlineData(32, 0, true)]
    [InlineData(32, 3, false)]
    [InlineData(-1, -1, false)]
    public void UsesPhysicalCapacityOrAvailableMemory(int totalGiB, int availableGiB, bool expected)
    {
        Assert.Equal(expected, GcFootprint.Constrained(new HostMemoryAvailability(64L << 30,
            (long)availableGiB << 30, (long)totalGiB << 30)));
    }

    // macOS readings: hw.memsize total, free + file-backed pages available, no commit figure (-1).
    [Theory]
    [InlineData(16L << 30, 6L << 30, true)]
    [InlineData(8L << 30, 3L << 30, true)]
    [InlineData(24L << 30, 6L << 30, false)]
    [InlineData(24L << 30, 3L << 29, true)]
    [InlineData(24L << 30, -1L, false)]
    public void MacHostsAreCompactAtSixteenGigabytesOrWhenLittleIsAvailable(long total, long available, bool expected)
    {
        Assert.Equal(expected, GcFootprint.Constrained(new HostMemoryAvailability(-1, available, total)));
    }

    [Fact]
    public void OnMacOSTheDecisionReadsTheHost()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var memory = GcFootprint.ReadMemory();
        Assert.True(memory.TotalPhysicalBytes > 0);
        Assert.InRange(memory.AvailablePhysicalBytes, 1, memory.TotalPhysicalBytes);
        Assert.Equal(memory.TotalPhysicalBytes <= GcFootprint.SmallHostBytes || memory.AvailablePhysicalBytes <= 2L << 30,
            GcFootprint.Constrained(memory));
    }

    [Theory]
    [InlineData(false, "4000000")]
    [InlineData(true, "4000000")]
    public void SelectsOnlyMissingChildDefaults(bool compact, string gen0)
    {
        var env = new Dictionary<string, string>();
        var selected = GcFootprint.MissingDefaults(compact, env.GetValueOrDefault).ToDictionary();
        Assert.Equal(gen0, selected["DOTNET_GCgen0size"]);
        Assert.Equal(gen0, selected["DOTNET_GCGen0MaxBudget"]);
        Assert.DoesNotContain("DOTNET_GCgen0MaxBudget", selected.Keys);
        Assert.Equal(compact ? "5" : null, selected.GetValueOrDefault("DOTNET_GCConserveMemory"));
        env["DOTNET_GCgen0size"] = "2000000";
        env["COMPlus_GCConserveMemory"] = "1";
        selected = GcFootprint.MissingDefaults(compact, env.GetValueOrDefault).ToDictionary();
        Assert.DoesNotContain("DOTNET_GCgen0size", selected.Keys);
        Assert.DoesNotContain("DOTNET_GCConserveMemory", selected.Keys);
        Assert.Equal("8000000", selected["DOTNET_GCGen1MaxBudget"]);
        env["COMPlus_GCGen1MaxBudget"] = "100000";
        Assert.DoesNotContain(GcFootprint.MissingDefaults(compact, env.GetValueOrDefault),
            pair => pair.Key == "DOTNET_GCGen1MaxBudget");
    }
}
