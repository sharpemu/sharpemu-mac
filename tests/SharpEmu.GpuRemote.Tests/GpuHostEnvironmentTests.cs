// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.GpuRemote.Tests;

/// <summary>
/// Draw and dispatch replay live wholly in the GPU host (process B): the shared engine that seals and replays and the
/// Metal host that binds both run there, so nothing of replay crosses the channel. What does cross is the switches:
/// B reads SHARPEMU_DRAW_REPLAY and SHARPEMU_DISPATCH_REPLAY from the environment A starts it with.
/// </summary>
public sealed class GpuHostEnvironmentTests
{
    [Theory]
    [InlineData("SHARPEMU_DRAW_REPLAY")]
    [InlineData("SHARPEMU_DISPATCH_REPLAY")]
    // The pad is read in the GPU process: it needs the launch's input settings and the launcher's live channel file.
    [InlineData("SHARPEMU_INPUT")]
    [InlineData("SHARPEMU_INPUT_CHANNEL_FILE")]
    public void TheGpuHostIsStartedWithTheReplaySwitch(string name)
    {
        var saved = Environment.GetEnvironmentVariable(name);
        try
        {
            Environment.SetEnvironmentVariable(name, "0");
            Assert.Contains($"{name}=0", GpuProcessLauncher.EnvironmentBlock());
            Environment.SetEnvironmentVariable(name, null);
            Assert.DoesNotContain(GpuProcessLauncher.EnvironmentBlock(), entry => entry.StartsWith($"{name}=", StringComparison.Ordinal));
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, saved);
        }
    }

    // Upstream 7a25bbea34 caps the gen0 budget of its game processes (GcFootprint); the GPU host is started by
    // GpuProcessLauncher instead, which sets the same cap beside the gen0 size and keeps one the user set. The runtime
    // reads the cap as GCGen0MaxBudget, case-sensitively on macOS; a cap under the old GCgen0MaxBudget spelling, which
    // it ignores, is passed on under the one it reads.
    [Fact]
    public void TheGpuHostIsStartedWithTheGen0BudgetCapUnlessTheUserSetOne()
    {
        const string name = "DOTNET_GCGen0MaxBudget";
        const string legacy = "DOTNET_GCgen0MaxBudget";
        var block = GpuProcessLauncher.EnvironmentBlock(new System.Collections.Hashtable());
        Assert.Contains($"{name}=0x4000000", block);

        block = GpuProcessLauncher.EnvironmentBlock(new System.Collections.Hashtable { [name] = "0" });
        Assert.Single(block, entry => entry.StartsWith($"{name}=", StringComparison.Ordinal));
        Assert.Contains($"{name}=0", block);

        block = GpuProcessLauncher.EnvironmentBlock(new System.Collections.Hashtable { [legacy] = "0x8000000" });
        Assert.Single(block, entry => entry.StartsWith($"{name}=", StringComparison.Ordinal));
        Assert.Contains($"{name}=0x8000000", block);
    }

    // Without it a compacted heap keeps a gen1 budget of up to half a segment committed, in each of the host's four heaps.
    [Fact]
    public void TheGpuHostIsStartedWithTheGen1BudgetCapUnlessTheUserSetOne()
    {
        const string name = "DOTNET_GCGen1MaxBudget";
        Assert.Contains($"{name}=0x4000000", GpuProcessLauncher.EnvironmentBlock(new System.Collections.Hashtable()));

        foreach (var variable in new[] { name, GpuProcessLauncher.HostOverridePrefix + "GCGen1MaxBudget" })
        {
            var block = GpuProcessLauncher.EnvironmentBlock(new System.Collections.Hashtable { [variable] = "0" });
            Assert.Single(block, entry => entry.StartsWith($"{name}=", StringComparison.Ordinal));
            Assert.Contains($"{name}=0", block);
        }
    }

    // SHARPEMU_GPU_HOST_DOTNET_<name> sets DOTNET_<name> for the GPU host alone: it replaces the value this process
    // inherited (the bundle sets the GC budgets for the emulator), and an empty one drops it so the host default applies.
    [Fact]
    public void AHostOverrideReplacesTheInheritedRuntimeVariable()
    {
        const string prefix = GpuProcessLauncher.HostOverridePrefix;
        var environment = new System.Collections.Hashtable
        {
            ["DOTNET_GCgen0size"] = "0x1000000",
            [prefix + "GCgen0size"] = "0x2000000",
            [prefix + "GCgen1size"] = "0x3000000",
        };
        var block = GpuProcessLauncher.EnvironmentBlock(environment);
        Assert.Single(block, entry => entry.StartsWith("DOTNET_GCgen0size=", StringComparison.OrdinalIgnoreCase));
        Assert.Contains("DOTNET_GCgen0size=0x2000000", block);
        Assert.Contains("DOTNET_GCgen1size=0x3000000", block);

        environment[prefix + "GCgen0size"] = "";
        environment.Remove(prefix + "GCgen1size");
        block = GpuProcessLauncher.EnvironmentBlock(environment);
        Assert.Single(block, entry => entry.StartsWith("DOTNET_GCgen0size=", StringComparison.OrdinalIgnoreCase));
        Assert.Contains("DOTNET_GCgen0size=0x4000000", block);
        Assert.DoesNotContain(block, entry => entry.StartsWith("DOTNET_GCgen1size=", StringComparison.OrdinalIgnoreCase));
    }
}
