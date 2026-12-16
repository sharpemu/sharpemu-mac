// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

// The product's fork-free child start (HostChildProcess), as its callers use it: the GNM load-exec supervisor
// (a child in this process group that shares stdio, killed with its children, waited for without a deadline),
// the sandbox self-test and probe (a refused start is a Win32Exception), and codesign (Run with a deadline).
// The forced-GC stress is SpawnedProcessTests.ChildrenStartWhileCollectionsRunBackToBack.
public sealed class HostChildProcessTests
{
    [Fact]
    public void RunReturnsTheExitCodeAndOutput()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = HostChildProcess.Run(
            new HostChildProcessStartInfo("/bin/sh", ["-c", "echo hello; exit 7"]) { CaptureOutput = true },
            TimeSpan.FromSeconds(30));
        Assert.True(result.Completed);
        Assert.Equal(7, result.ExitCode);
        Assert.Equal("hello", result.Output.Trim());
    }

    [Fact]
    public void AChildEndedByASignalExitsWith128PlusTheSignal()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = HostChildProcess.Run(new HostChildProcessStartInfo("/bin/sh", ["-c", "kill -TERM $$"]), TimeSpan.FromSeconds(30));
        Assert.True(result.Completed);
        Assert.Equal(128 + 15, result.ExitCode);
    }

    [Fact]
    public void ARefusedStartIsAWin32ExceptionWithTheErrno()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var missing = Assert.Throws<Win32Exception>(() =>
            HostChildProcess.Start(new HostChildProcessStartInfo("/nonexistent/sharpemu-no-such-program")));
        Assert.Equal(2, missing.NativeErrorCode); // ENOENT
        var file = Path.GetTempFileName(); // exists, not executable: EACCES, what a sandbox probe counts as denied
        try
        {
            var refused = Assert.Throws<Win32Exception>(() => HostChildProcess.Start(new HostChildProcessStartInfo(file)));
            Assert.Equal(13, refused.NativeErrorCode);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void KillingAChildInThisProcessGroupAlsoKillsItsChildren()
    {
        if (OperatingSystem.IsWindows()) return;
        var marker = Path.GetTempFileName();
        try
        {
            using var child = HostChildProcess.Start(new HostChildProcessStartInfo(
                "/bin/sh", ["-c", $"sleep 900 & echo $! > '{marker}'; wait"]) { OwnProcessGroup = false });
            var clock = Stopwatch.StartNew();
            while (new FileInfo(marker).Length == 0 && clock.Elapsed < TimeSpan.FromSeconds(30)) Thread.Sleep(20);
            var grandchild = int.Parse(File.ReadAllText(marker).Trim());
            Assert.False(child.HasExited);

            child.Kill();

            Assert.True(child.HasExited);
            Assert.Equal(128 + 9, child.ExitCode);
            Assert.True(IsGoneSoon(grandchild), "the child's own child survived the kill");
        }
        finally
        {
            File.Delete(marker);
        }
    }

    [Fact]
    public void WaitingWithoutADeadlineToleratesAnotherThreadAskingWhetherItExited()
    {
        if (OperatingSystem.IsWindows()) return;
        using var child = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sh", ["-c", "sleep 1; exit 5"]));
        using var stop = new CancellationTokenSource();
        var asker = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested) _ = child.HasExited;
        });
        Assert.True(child.WaitForExit());
        stop.Cancel();
        asker.GetAwaiter().GetResult();
        Assert.Equal(5, child.ExitCode);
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
