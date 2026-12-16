// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed class SpawnedProcessTests
{
    private static readonly IReadOnlyDictionary<string, string?> NoChanges = new Dictionary<string, string?>();

    [Fact]
    public async Task TheExitCodeAndBothStreamsComeBack()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = await SpawnedProcess.RunAsync("/bin/sh", ["-c", "echo to-stdout; echo to-stderr >&2; exit 3"],
            NoChanges, TimeSpan.FromSeconds(30));
        Assert.True(result.Completed, result.Output);
        Assert.Equal(3, result.ExitCode);
        Assert.Contains("to-stdout", result.Output, StringComparison.Ordinal);
        Assert.Contains("to-stderr", result.Output, StringComparison.Ordinal);
    }

    [Fact]
    public async Task EnvironmentChangesAreSetAndRemovedForTheChildOnly()
    {
        if (OperatingSystem.IsWindows()) return;
        const string inherited = "SHARPEMU_SPAWN_TEST_INHERITED";
        const string removed = "SHARPEMU_SPAWN_TEST_REMOVED";
        const string added = "SHARPEMU_SPAWN_TEST_ADDED";
        Environment.SetEnvironmentVariable(inherited, "kept");
        Environment.SetEnvironmentVariable(removed, "present");
        try
        {
            var result = await SpawnedProcess.RunAsync("/bin/sh",
                ["-c", $"echo \"inherited=${{{inherited}-unset}} removed=${{{removed}-unset}} added=${{{added}-unset}}\""],
                new Dictionary<string, string?> { [removed] = null, [added] = "set" }, TimeSpan.FromSeconds(30));
            Assert.True(result.Completed, result.Output);
            Assert.Equal("inherited=kept removed=unset added=set", result.Output.Trim());
            Assert.Equal("present", Environment.GetEnvironmentVariable(removed));
        }
        finally
        {
            Environment.SetEnvironmentVariable(inherited, null);
            Environment.SetEnvironmentVariable(removed, null);
        }
    }

    // A worker that never exits must fail the test at the deadline, not hang the run, and must not
    // leave its own children running (a test host it started, here a sleep).
    [Fact]
    public async Task AChildThatNeverExitsIsKilledWithItsChildrenAtTheDeadline()
    {
        if (OperatingSystem.IsWindows()) return;
        var described = -1;
        var clock = Stopwatch.StartNew();
        var result = await SpawnedProcess.RunAsync("/bin/sh", ["-c", "sleep 600 & echo grandchild=$!; wait"],
            NoChanges, TimeSpan.FromSeconds(2),
            pid =>
            {
                described = pid;
                return Task.FromResult("\ndescribed");
            });
        clock.Stop();

        Assert.False(result.Completed, result.Output);
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(30), $"took {clock.Elapsed}");
        Assert.True(described > 0);
        Assert.EndsWith("\ndescribed", result.Output, StringComparison.Ordinal);
        var line = result.Output.Split('\n').Single(text => text.StartsWith("grandchild=", StringComparison.Ordinal));
        var grandchild = int.Parse(line["grandchild=".Length..]);
        Assert.True(IsGoneSoon(described), "the child survived its timeout");
        // Killed with the group; launchd or init reaps the orphan shortly after.
        Assert.True(IsGoneSoon(grandchild), "the child's own child survived the timeout");
    }

    // The isolated workers are started while the rest of the suite allocates on every core. Under
    // Rosetta a fork there could deadlock against a collection (dotnet/runtime#89272); posix_spawn
    // does not fork. Here collections run back to back while children are started.
    [Fact]
    public async Task ChildrenStartWhileCollectionsRunBackToBack()
    {
        if (OperatingSystem.IsWindows()) return;
        using var stop = new CancellationTokenSource();
        var collectors = Enumerable.Range(0, 3).Select(collector => Task.Factory.StartNew(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                _ = new byte[4096];
                GC.Collect(0, GCCollectionMode.Forced, blocking: true);
            }
        }, TaskCreationOptions.LongRunning)).ToArray();
        try
        {
            for (var index = 0; index < 100; index++)
            {
                var result = await SpawnedProcess.RunAsync("/usr/bin/true", [], NoChanges, TimeSpan.FromSeconds(60));
                Assert.True(result.Completed && result.ExitCode == 0, $"start {index}: exit={result.ExitCode} {result.Output}");
            }
        }
        finally
        {
            stop.Cancel();
            await Task.WhenAll(collectors);
        }
    }

    private static bool IsGoneSoon(int pid)
    {
        var clock = Stopwatch.StartNew();
        while (kill(pid, 0) == 0)
        {
            if (clock.Elapsed > TimeSpan.FromSeconds(10)) return false;
            Thread.Sleep(20);
        }

        return true;
    }

    [DllImport("libc")]
    private static extern int kill(int pid, int signal);
}
