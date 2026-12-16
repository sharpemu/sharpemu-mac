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
// The update helper's tools (stdout and stderr apart, a working directory) and the forced-GC stress, which runs
// in a watchdog-guarded child process (RosettaSafeFlushTests), are covered elsewhere.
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
    public void StderrCanBeCapturedApartAndTheChildCanStartInAnotherDirectory()
    {
        if (OperatingSystem.IsWindows()) return;
        var directory = Directory.CreateTempSubdirectory("sharpemu-child-cwd").FullName;
        try
        {
            using var child = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sh", ["-c", "pwd -P; echo err >&2"])
            {
                CaptureOutput = true,
                SeparateStandardError = true,
                WorkingDirectory = directory,
            });
            Assert.True(child.WaitForExit(TimeSpan.FromSeconds(60)));
            Assert.Equal(0, child.ExitCode);
            Assert.Equal(RealPath(directory),
                child.ReadOutput().Trim());
            Assert.Equal("err", child.ReadError().Trim());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // ProcessExitWatch counted ECHILD as an exit; so does HostChildProcess. Another reaper (here the test itself,
    // as an inherited SIGCHLD=SIG_IGN would) took the status: exited, code unknown, no exception.
    [Fact]
    public unsafe void AChildSomeoneElseReapedHasExitedWithAnUnknownCode()
    {
        if (!OperatingSystem.IsMacOS()) return;
        using var child = HostChildProcess.Start(new HostChildProcessStartInfo("/usr/bin/true"));
        int status;
        Assert.Equal(child.Id, waitpid(child.Id, &status, 0));

        Assert.True(child.HasExited);
        Assert.Equal(-1, child.ExitCode);
        Assert.True(child.WaitForExit(TimeSpan.Zero));
        child.Kill(); // nothing to kill, and no signal to a pid that may have been reused
    }

    // As Process.Start: a signal this process ignores stays ignored in the child (nohup's SIGHUP keeps a
    // re-exec'd emulator alive), while handled ones start at their default.
    [Fact]
    public unsafe void AnIgnoredSignalStaysIgnoredInTheChild()
    {
        if (!OperatingSystem.IsMacOS()) return;
        const int SIGHUP = 1;
        SigAction ignore = new() { Handler = 1 }; // SIG_IGN
        SigAction previous;
        Assert.Equal(0, sigaction(SIGHUP, &ignore, &previous));
        try
        {
            // A shell keeps a signal that was ignored when it started ignored, so it survives its own SIGHUP.
            var result = HostChildProcess.Run(new HostChildProcessStartInfo("/bin/sh", ["-c", "kill -HUP $$; echo survived"])
            {
                CaptureOutput = true,
            }, TimeSpan.FromSeconds(60));
            Assert.True(result.Completed, result.Output);
            Assert.True(result.ExitCode == 0, $"SIGHUP was not ignored in the child: exit {result.ExitCode} {result.Output}");
            Assert.Equal("survived", result.Output.Trim());
        }
        finally
        {
            _ = sigaction(SIGHUP, &previous, null);
        }
    }

    private static string RealPath(string path) =>
        path.StartsWith("/var/", StringComparison.Ordinal) ? "/private" + path : path;

    [Fact]
    public void KillingAChildInThisProcessGroupAlsoKillsItsChildren()
    {
        if (OperatingSystem.IsWindows()) return;
        var marker = Path.GetTempFileName();
        HostChildProcess? child = null;
        var grandchild = -1;
        try
        {
            child = HostChildProcess.Start(new HostChildProcessStartInfo(
                "/bin/sh", ["-c", $"sleep 900 & echo $! > '{marker}'; wait"]) { OwnProcessGroup = false });
            var clock = Stopwatch.StartNew();
            while (new FileInfo(marker).Length == 0 && clock.Elapsed < TimeSpan.FromSeconds(30)) Thread.Sleep(20);
            grandchild = int.Parse(File.ReadAllText(marker).Trim());
            Assert.False(child.HasExited);

            child.Kill();

            Assert.True(child.HasExited);
            Assert.Equal(128 + 9, child.ExitCode);
            Assert.True(IsGoneSoon(grandchild), "the child's own child survived the kill");
        }
        finally
        {
            // A failed assertion must not leave sh and its 900 s sleep running.
            child?.Kill();
            child?.Dispose();
            if (grandchild > 0) _ = kill(grandchild, 9);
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

    [DllImport("libc")]
    private static extern unsafe int waitpid(int pid, int* status, int options);

    [StructLayout(LayoutKind.Sequential)]
    private struct SigAction
    {
        public nint Handler;
        public uint Mask;
        public int Flags;
    }

    [DllImport("libc")]
    private static extern unsafe int sigaction(int signal, SigAction* action, SigAction* previous);
}
