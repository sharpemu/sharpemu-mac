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
            while (!stop.IsCancellationRequested)
            {
                _ = child.HasExited;
                GcSafePoint.Poll();
            }
        });
        Assert.True(child.WaitForExit());
        stop.Cancel();
        asker.GetAwaiter().GetResult();
        Assert.Equal(5, child.ExitCode);
    }

    private static readonly TimeSpan PipeTimeout = TimeSpan.FromSeconds(60);

    // The GUI's emulator and log-stream children: stdout and stderr read line by line while the child runs, and an
    // exit notification that needs no polling (WhenExited).
    [Fact]
    public async Task PipedOutputIsReadWhileTheChildRunsAndItsExitIsReported()
    {
        if (OperatingSystem.IsWindows()) return;
        var gate = Path.Combine(Path.GetTempPath(), $"sharpemu-pipe-gate-{Guid.NewGuid():N}");
        using var child = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sh",
            ["-c", $"echo first; echo oops >&2; while [ ! -e '{gate}' ]; do sleep 0.05; done; echo last; exit 4"])
        {
            PipeOutput = true,
        });
        using var stdout = new StreamReader(child.StandardOutput!);
        using var stderr = new StreamReader(child.StandardError!);
        try
        {
            Assert.Equal("first", await stdout.ReadLineAsync().WaitAsync(PipeTimeout));
            Assert.Equal("oops", await stderr.ReadLineAsync().WaitAsync(PipeTimeout));
            var exit = child.WhenExited();
            Assert.False(exit.IsCompleted);

            File.WriteAllText(gate, "");
            Assert.Equal(4, await exit.WaitAsync(PipeTimeout));
            Assert.Equal("last", (await stdout.ReadToEndAsync().WaitAsync(PipeTimeout)).Trim());
            Assert.Equal("", await stderr.ReadToEndAsync().WaitAsync(PipeTimeout));
            Assert.True(child.HasExited);
            Assert.Equal(4, child.ExitCode);
        }
        finally
        {
            child.Kill();
            File.Delete(gate);
        }
    }

    // The documented choice: as with Process's redirected streams, a descendant left holding the pipes keeps them
    // from end-of-file, and the exit is reported without waiting for it.
    [Fact]
    public async Task TheExitIsReportedWhileADescendantStillHoldsThePipes()
    {
        if (OperatingSystem.IsWindows()) return;
        using var child = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sh", ["-c", "sleep 60 & echo $!; exit 3"])
        {
            PipeOutput = true,
        });
        using var stdout = new StreamReader(child.StandardOutput!);
        child.StandardError!.Dispose();
        var grandchild = int.Parse((await stdout.ReadLineAsync().WaitAsync(PipeTimeout))!.Trim());
        try
        {
            Assert.Equal(3, await child.WhenExited().WaitAsync(PipeTimeout));
            var rest = stdout.ReadToEndAsync();
            await Task.Delay(300);
            Assert.False(rest.IsCompleted, "end-of-file arrived while the descendant still held stdout");

            Assert.Equal(0, kill(grandchild, 9));
            Assert.Equal("", await rest.WaitAsync(PipeTimeout));
        }
        finally
        {
            _ = kill(grandchild, 9);
        }
    }

    // The exit watch and the other reapers (HasExited, Kill) share one status: whichever takes it completes the watch.
    [Fact]
    public async Task WhenExitedCompletesForAChildAlreadyReapedOrKilledMeanwhile()
    {
        if (!OperatingSystem.IsMacOS()) return;
        using var quick = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sh", ["-c", "exit 6"]));
        Assert.True(quick.WaitForExit(PipeTimeout));
        Assert.Equal(6, await quick.WhenExited().WaitAsync(PipeTimeout));

        using var sleeper = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sleep", ["60"]));
        var exit = sleeper.WhenExited();
        await Task.Delay(200);
        Assert.False(exit.IsCompleted);
        sleeper.Kill();
        Assert.Equal(128 + 9, await exit.WaitAsync(PipeTimeout));
        Assert.Same(exit, sleeper.WhenExited());
        Assert.Equal(128 + 9, sleeper.ExitCode);
    }

    // Process.Start throws DirectoryNotFoundException for a missing working directory; posix_spawn's chdir action
    // fails with ENOENT, which read as if the program were missing.
    [Fact]
    public void AMissingWorkingDirectoryIsReportedAsSuch()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var missing = Path.Combine(Path.GetTempPath(), $"sharpemu-no-such-dir-{Guid.NewGuid():N}");
        var error = Assert.Throws<DirectoryNotFoundException>(() =>
            HostChildProcess.Start(new HostChildProcessStartInfo("/usr/bin/true") { WorkingDirectory = missing }));
        Assert.Contains(missing, error.Message);

        // A refused start with pipes closes both ends of both pipes (two descriptors each would leak otherwise; the
        // margin is for other tests opening files meanwhile).
        var before = Directory.GetFileSystemEntries("/dev/fd").Length;
        for (var attempt = 0; attempt < 100; attempt++)
        {
            Assert.Throws<DirectoryNotFoundException>(() => HostChildProcess.Start(
                new HostChildProcessStartInfo("/usr/bin/true") { WorkingDirectory = missing, PipeOutput = true }));
        }

        var grown = Directory.GetFileSystemEntries("/dev/fd").Length - before;
        Assert.True(grown < 50, $"{grown} descriptors more after 100 refused starts with pipes");
    }

    // As Process.Start: a relative program path is resolved against this process's directory, not the child's.
    [Fact]
    public void ARelativeProgramPathIsThisProcesssNotTheWorkingDirectorys()
    {
        if (OperatingSystem.IsWindows()) return;
        var directory = Directory.CreateTempSubdirectory("sharpemu-child-relative").FullName;
        try
        {
            var relative = Path.GetRelativePath(Environment.CurrentDirectory, "/bin/sh");
            Assert.Contains('/', relative);
            var result = HostChildProcess.Run(new HostChildProcessStartInfo(relative, ["-c", "echo ran"])
            {
                CaptureOutput = true,
                WorkingDirectory = directory,
            }, TimeSpan.FromSeconds(60));
            Assert.True(result.Completed);
            Assert.Equal("ran", result.Output.Trim());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void PipedAndCapturedOutputCannotBeCombined()
    {
        Assert.Throws<ArgumentException>(() => HostChildProcess.Start(
            new HostChildProcessStartInfo("/usr/bin/true") { PipeOutput = true, CaptureOutput = true }));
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
