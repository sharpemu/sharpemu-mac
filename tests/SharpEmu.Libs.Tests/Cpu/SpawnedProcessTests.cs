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
    // leave its own children running (a test host it started, here a sleep). The deadline is short;
    // the description (taken before the kill) waits until the child has started its own child, so a
    // /bin/sh that Rosetta starts slowly on a loaded machine is still killed with a child to check.
    [Fact]
    public async Task AChildThatNeverExitsIsKilledWithItsChildrenAtTheDeadline()
    {
        if (OperatingSystem.IsWindows()) return;
        var marker = Path.GetTempFileName();
        var described = -1;
        var grandchild = -1;
        try
        {
            var clock = Stopwatch.StartNew();
            var result = await SpawnedProcess.RunAsync("/bin/sh", ["-c", $"sleep 600 & echo $! > '{marker}'; wait"],
                NoChanges, TimeSpan.FromSeconds(2),
                async pid =>
                {
                    described = pid;
                    var ready = Stopwatch.StartNew();
                    while (new FileInfo(marker).Length == 0 && ready.Elapsed < TimeSpan.FromSeconds(60))
                    {
                        await Task.Delay(20);
                    }

                    return "\ndescribed";
                });
            clock.Stop();
            grandchild = int.TryParse(File.ReadAllText(marker).Trim(), out var started) ? started : -1;

            Assert.False(result.Completed, result.Output);
            Assert.True(clock.Elapsed < TimeSpan.FromSeconds(90), $"took {clock.Elapsed}");
            Assert.True(described > 0);
            Assert.EndsWith("\ndescribed", result.Output, StringComparison.Ordinal);
            Assert.True(grandchild > 0, "the child never started its own child");
            Assert.True(IsGoneSoon(described), "the child survived its timeout");
            // Killed with the group; launchd or init reaps the orphan shortly after.
            Assert.True(IsGoneSoon(grandchild), "the child's own child survived the timeout");
        }
        finally
        {
            if (grandchild > 0) _ = kill(grandchild, 9);
            File.Delete(marker);
        }
    }

    // The in-process forced-GC stress that used to be here could freeze the whole x64 run when
    // Rosetta stalled a collection; it moved to RosettaSafeFlushTests, which runs it in a child
    // process under a watchdog.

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
