// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.GUI;
using SharpEmu.HLE.Host.Sandbox;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

// The launcher's children on macOS, started with posix_spawn (HostChildProcess) rather than a forking Process.Start:
// the emulator (EmulatorProcess, here a shell script in its place), the sandbox log stream and the `open` helper.
public sealed class MacChildProcessSitesTests : IDisposable
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(60);
    private const string LauncherVariable = "SHARPEMU_SPAWN_SITES_TEST_VALUE";

    private readonly string _root = Directory.CreateTempSubdirectory("sharpemu-spawn-sites").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    [Fact]
    public void TheEmulatorsOutputArrivesLineByLineAndItsExitCodeOnce()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var work = Directory.CreateDirectory(Path.Combine(_root, "work dir")).FullName;
        var exe = Script($"""
            echo "cwd=$(pwd -P)"
            echo "owner=$SHARPEMU_OWNER_PID"
            echo "sandbox=$SHARPEMU_SANDBOX"
            echo "value=${LauncherVariable}"
            echo "args=$1|$2"
            echo "warning é" >&2
            exit 7
            """);
        using var emulator = new EmulatorProcess { SandboxEnabled = false };
        var output = new Output(emulator);

        emulator.Start(exe, ["--first", "game path"], work, new Dictionary<string, string?> { [LauncherVariable] = "from the launcher" });
        Assert.Null(Environment.GetEnvironmentVariable(LauncherVariable)); // scoped to the start, as before

        Assert.True(output.Exited.Wait(Timeout), "no exit event");
        output.WaitForLines(6);
        Thread.Sleep(300);
        Assert.Equal([7], output.ExitCodes.ToArray());
        Assert.False(emulator.IsRunning);
        Assert.Equal(0, emulator.ProcessId);

        var expectedSandbox = SandboxLaunchPolicy.ShouldSandbox(false, Environment.GetEnvironmentVariable(SandboxLaunchPolicy.Variable)) ? "1" : "0";
        Assert.Equal(
            [
                ($"cwd={RealPath(work)}", false),
                ($"owner={Environment.ProcessId}", false),
                ($"sandbox={expectedSandbox}", false),
                ("value=from the launcher", false),
                ("args=--first|game path", false),
            ],
            output.Lines.Where(line => !line.IsError).ToArray());
        Assert.Equal([("warning é", true)], output.Lines.Where(line => line.IsError).ToArray());
    }

    // The old Process path finished a child that exited before it was tracked as running; the exit watch reports a
    // child that is gone already, so the event still comes, once.
    [Fact]
    public void AnEmulatorThatExitsAtOnceStillReportsItsExitOnce()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var exe = Script("exit 3");
        for (var run = 0; run < 3; run++)
        {
            using var emulator = new EmulatorProcess { SandboxEnabled = false };
            var output = new Output(emulator);
            emulator.Start(exe, [], _root);
            Assert.True(output.Exited.Wait(Timeout), "no exit event");
            Thread.Sleep(100);
            Assert.Equal([3], output.ExitCodes.ToArray());
        }
    }

    // Stop sends SIGTERM (to the emulator's group once it leads one; this script does not, so to the process).
    [Fact]
    public void StopEndsTheEmulatorCooperativelyWithTheHostStopCode()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var exe = Script("""
            trap 'echo stopping; exit 0' TERM
            echo "pid=$$"
            while :; do sleep 0.05; done
            """);
        using var emulator = new EmulatorProcess { SandboxEnabled = false };
        var output = new Output(emulator);
        emulator.Start(exe, [], _root);
        var pid = output.WaitForPid();
        Assert.True(emulator.IsRunning);
        Assert.Equal(pid, emulator.ProcessId);

        emulator.Stop();

        Assert.True(output.Exited.Wait(Timeout), "no exit event");
        Assert.Equal([EmulatorProcess.HostStopExitCode], output.ExitCodes.ToArray());
        output.WaitForLines(2);
        Assert.Contains(("stopping", false), output.Lines);
        Assert.True(IsReaped(pid));
    }

    // An emulator that does not leave after the SIGTERM is killed after the grace period (five seconds).
    [Fact]
    public void DisposingKillsAnEmulatorThatIgnoresTheStopAfterTheGracePeriod()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var exe = Script("""
            trap '' TERM
            echo "pid=$$"
            while :; do sleep 0.05; done
            """);
        var emulator = new EmulatorProcess { SandboxEnabled = false };
        var output = new Output(emulator);
        emulator.Start(exe, [], _root);
        var pid = output.WaitForPid();
        var clock = Stopwatch.StartNew();

        emulator.Dispose();

        Assert.False(output.Exited.Wait(TimeSpan.FromSeconds(2)), "the emulator left although it ignores SIGTERM");
        Assert.True(output.Exited.Wait(Timeout), "no exit event");
        Assert.True(clock.Elapsed >= TimeSpan.FromSeconds(4), $"killed after {clock.Elapsed}, before the grace period");
        Assert.Equal([EmulatorProcess.HostStopExitCode], output.ExitCodes.ToArray());
        Assert.True(IsReaped(pid));
    }

    [Fact]
    public void AnEmulatorThatCannotStartThrowsAndIsNotRunning()
    {
        if (!OperatingSystem.IsMacOS()) return;
        using var emulator = new EmulatorProcess { SandboxEnabled = false };
        Assert.Throws<Win32Exception>(() => emulator.Start(Path.Combine(_root, "missing"), [], _root));
        Assert.False(emulator.IsRunning);
        Assert.Equal(0, emulator.ProcessId);
    }

    [Fact]
    public void TheSandboxLogStreamRunsUntilTheMonitorIsDisposed()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var monitor = MacSandboxDenyMonitor.TryStart(Environment.ProcessId, out var error);
        Assert.True(monitor is not null, error);
        var pid = monitor.ToolProcessId;
        Thread.Sleep(200);
        Assert.Equal(0, kill(pid, 0));

        monitor.Dispose();

        Assert.True(IsReaped(pid), "the log tool was left running or unreaped");

        // A tool that ends on its own (here killed from outside) is reaped then, not left a zombie until Dispose.
        using var second = MacSandboxDenyMonitor.TryStart(Environment.ProcessId, out error);
        Assert.True(second is not null, error);
        Assert.Equal(0, kill(second.ToolProcessId, 9));
        Assert.True(IsReaped(second.ToolProcessId), "a log tool that exited on its own was left unreaped");
    }

    [Fact]
    public async Task TheOpenHelperReportsTheToolsExitCode()
    {
        if (!OperatingSystem.IsMacOS()) return;
        // /bin/ls in place of /usr/bin/open, which would open a window.
        Assert.Equal(0, await MacShellOpen.Run("/bin/ls", _root).WaitAsync(Timeout));
        Assert.NotEqual(0, await MacShellOpen.Run("/bin/ls", Path.Combine(_root, "missing")).WaitAsync(Timeout));
        // Refused at once (no tool started): a leading '-' would be read as an option of open.
        Assert.Throws<ArgumentException>(() => { _ = MacShellOpen.Run("/bin/ls", "-la"); });
        Assert.Throws<ArgumentException>(() => { _ = MacShellOpen.Run("/bin/ls", ""); });
    }

    [System.Runtime.Versioning.SupportedOSPlatform("macos")]
    private string Script(string body)
    {
        var path = Path.Combine(_root, $"emulator-{Guid.NewGuid():N}.sh");
        File.WriteAllText(path, "#!/bin/sh\n" + body + "\n");
        File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        return path;
    }

    private static string RealPath(string path) =>
        path.StartsWith("/var/", StringComparison.Ordinal) ? "/private" + path : path;

    // Gone from the process table: neither running nor a zombie left unreaped.
    private static bool IsReaped(int pid)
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

    private sealed class Output
    {
        public Output(EmulatorProcess emulator)
        {
            emulator.OutputReceived += (line, isError) => Lines.Enqueue((line, isError));
            emulator.Exited += code =>
            {
                ExitCodes.Enqueue(code);
                Exited.Set();
            };
        }

        public ConcurrentQueue<(string Line, bool IsError)> Lines { get; } = new();

        public ConcurrentQueue<int> ExitCodes { get; } = new();

        public ManualResetEventSlim Exited { get; } = new();

        public void WaitForLines(int count)
        {
            var clock = Stopwatch.StartNew();
            while (Lines.Count < count)
            {
                Assert.True(clock.Elapsed < Timeout, $"{Lines.Count} of {count} lines: {string.Join(" / ", Lines)}");
                Thread.Sleep(20);
            }
        }

        public int WaitForPid()
        {
            var clock = Stopwatch.StartNew();
            while (true)
            {
                if (Lines.FirstOrDefault(line => line.Line.StartsWith("pid=", StringComparison.Ordinal)) is { Line: { } line })
                {
                    return int.Parse(line["pid=".Length..], System.Globalization.CultureInfo.InvariantCulture);
                }

                Assert.True(clock.Elapsed < Timeout, "the script never printed its pid");
                Thread.Sleep(20);
            }
        }
    }
}
