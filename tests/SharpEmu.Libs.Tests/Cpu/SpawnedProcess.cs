// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Runs a child process to completion or to a deadline, for the tests that re-launch the test
/// assembly as an isolated worker.
/// </summary>
/// <remarks>
/// <para>On macOS the child is started with <c>posix_spawn</c>, never <c>fork</c>. .NET 10's
/// <see cref="Process"/> forks there (libSystem.Native imports <c>_fork</c>), and in an x86-64
/// process translated by Rosetta a <c>fork</c> can deadlock for good against the GC's
/// <c>FlushProcessWriteBuffers</c>, which calls <c>thread_get_state</c> on every thread
/// (dotnet/runtime#89272, #133797). A whole x64 SharpEmu.Libs.Tests run froze that way: one
/// thread inside <c>fork</c> under SystemNative_ForkAndExecProcess, the GC thread inside
/// <c>thread_get_state</c> from <c>SuspendEE</c>, every other thread waiting for the GC, no CPU
/// used for minutes. The emulator itself spawns its GPU host with <c>posix_spawn</c> for the same
/// kind of reason (GpuProcessLauncher).</para>
///
/// <para>The child gets its own process group, so a timeout kills the worker's own children
/// (vstest.console, the test host) too. Its stdout and stderr go to a file rather than a pipe, so
/// no surviving descendant can hold the output open and keep the caller waiting.</para>
/// </remarks>
internal static class SpawnedProcess
{
    internal sealed record Result(bool Completed, int ExitCode, string Output);

    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(20);
    private static readonly TimeSpan ReapAfterKill = TimeSpan.FromSeconds(10);

    /// <summary>
    /// Starts <paramref name="fileName"/> (looked up on PATH when it has no slash) with the current
    /// environment plus <paramref name="environment"/> (a null value removes a variable), and waits
    /// up to <paramref name="timeout"/>. A child still running then is described by
    /// <paramref name="describeBeforeKill"/> (given its pid), killed with its process group, and
    /// reported with <see cref="Result.Completed"/> false.
    /// </summary>
    public static Task<Result> RunAsync(
        string fileName,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string?> environment,
        TimeSpan timeout,
        Func<int, Task<string>>? describeBeforeKill = null) =>
        OperatingSystem.IsMacOS()
            ? RunSpawnedAsync(fileName, arguments, environment, timeout, describeBeforeKill)
            : RunWithProcessAsync(fileName, arguments, environment, timeout, describeBeforeKill);

    private static async Task<Result> RunSpawnedAsync(
        string fileName,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string?> environment,
        TimeSpan timeout,
        Func<int, Task<string>>? describeBeforeKill)
    {
        var outputPath = Path.GetTempFileName();
        var pid = 0;
        var reaped = false;
        try
        {
            pid = Spawn(fileName, arguments, environment, outputPath);
            var deadline = Stopwatch.StartNew();
            while (deadline.Elapsed < timeout)
            {
                if (TryReap(pid, out var exitCode))
                {
                    reaped = true;
                    return new Result(true, exitCode, ReadOutput(outputPath));
                }

                await Task.Delay(PollInterval).ConfigureAwait(false);
            }

            var description = describeBeforeKill is null ? "" : await describeBeforeKill(pid).ConfigureAwait(false);
            reaped = KillGroupAndReap(pid);
            return new Result(false, -1, ReadOutput(outputPath) + description);
        }
        finally
        {
            if (pid > 0 && !reaped)
            {
                KillGroupAndReap(pid);
            }

            File.Delete(outputPath);
        }
    }

    private static unsafe int Spawn(
        string fileName,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string?> environment,
        string outputPath)
    {
        var allocations = new List<nint>();
        nint attributes = 0;
        nint actions = 0;
        var attributesReady = false;
        var actionsReady = false;
        try
        {
            var argv = NativeStringArray([fileName, .. arguments], allocations);
            var envp = NativeStringArray(EnvironmentBlock(environment), allocations);
            var file = NativeString(fileName, allocations);

            Check(posix_spawnattr_init(&attributes), "posix_spawnattr_init");
            attributesReady = true;
            Check(posix_spawn_file_actions_init(&actions), "posix_spawn_file_actions_init");
            actionsReady = true;

            // Own process group (pgid = the child's pid), default dispositions for every signal the
            // test host handles or ignores, nothing blocked, and no descriptor of the test host
            // inherited except the three set up below.
            Check(posix_spawnattr_setflags(&attributes,
                PosixSpawnSetProcessGroup | PosixSpawnSetSignalDefault | PosixSpawnSetSignalMask | PosixSpawnCloseOnExecDefault),
                "posix_spawnattr_setflags");
            Check(posix_spawnattr_setpgroup(&attributes, 0), "posix_spawnattr_setpgroup");
            var defaults = ~((1u << (SigKill - 1)) | (1u << (SigStop - 1)));
            Check(posix_spawnattr_setsigdefault(&attributes, &defaults), "posix_spawnattr_setsigdefault");
            var mask = 0u;
            Check(posix_spawnattr_setsigmask(&attributes, &mask), "posix_spawnattr_setsigmask");

            var devNull = NativeString("/dev/null", allocations);
            var output = NativeString(outputPath, allocations);
            Check(posix_spawn_file_actions_addopen(&actions, 0, (byte*)devNull, OpenReadOnly, 0), "posix_spawn_file_actions_addopen(stdin)");
            Check(posix_spawn_file_actions_addopen(&actions, 1, (byte*)output, OpenWriteOnly | OpenTruncate, 0), "posix_spawn_file_actions_addopen(stdout)");
            Check(posix_spawn_file_actions_adddup2(&actions, 1, 2), "posix_spawn_file_actions_adddup2(stderr)");

            int pid;
            var error = posix_spawnp(&pid, (byte*)file, &actions, &attributes, (byte**)argv, (byte**)envp);
            if (error != 0)
            {
                throw new IOException($"posix_spawnp {fileName} failed: errno {error}");
            }

            return pid;
        }
        finally
        {
            if (actionsReady) _ = posix_spawn_file_actions_destroy(&actions);
            if (attributesReady) _ = posix_spawnattr_destroy(&attributes);
            foreach (var allocation in allocations)
            {
                NativeMemory.Free((void*)allocation);
            }
        }
    }

    // The runtime's SIGCHLD handling only reaps the children it started itself, so this child's
    // exit status stays here for waitpid.
    private static unsafe bool TryReap(int pid, out int exitCode)
    {
        int status;
        int result;
        do
        {
            result = waitpid(pid, &status, WaitNoHang);
        }
        while (result < 0 && Marshal.GetLastPInvokeError() == ErrnoInterrupted);

        if (result == pid)
        {
            var signal = status & 0x7F;
            exitCode = signal == 0 ? (status >> 8) & 0xFF : 128 + signal;
            return true;
        }

        if (result < 0)
        {
            throw new IOException($"waitpid({pid}) failed: errno {Marshal.GetLastPInvokeError()}");
        }

        exitCode = 0;
        return false;
    }

    // Killed before it is reaped, so the group id cannot have been reused yet. True when reaped.
    private static bool KillGroupAndReap(int pid)
    {
        _ = kill(-pid, SigKill);
        _ = kill(pid, SigKill);
        var deadline = Stopwatch.StartNew();
        while (deadline.Elapsed < ReapAfterKill)
        {
            if (TryReap(pid, out _))
            {
                return true;
            }

            Thread.Sleep(PollInterval);
        }

        return false;
    }

    private static string ReadOutput(string path)
    {
        try
        {
            return File.ReadAllText(path);
        }
        catch (IOException exception)
        {
            return $"(output not read: {exception.Message})";
        }
    }

    // Other hosts have no Rosetta: System.Diagnostics.Process, with the same deadline, group-wide kill and
    // bounded output reads.
    private static async Task<Result> RunWithProcessAsync(
        string fileName,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string?> environment,
        TimeSpan timeout,
        Func<int, Task<string>>? describeBeforeKill)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = fileName,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        foreach (var argument in arguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        foreach (var (name, value) in environment)
        {
            startInfo.Environment[name] = value;
        }

        using var process = Process.Start(startInfo) ??
            throw new InvalidOperationException($"Could not start {fileName}.");
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        try
        {
            await process.WaitForExitAsync().WaitAsync(timeout).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            var description = describeBeforeKill is null ? "" : await describeBeforeKill(process.Id).ConfigureAwait(false);
            process.Kill(entireProcessTree: true);
            await process.WaitForExitAsync().WaitAsync(ReapAfterKill).ConfigureAwait(false);
            return new Result(false, process.ExitCode, await ReadPipes(stdout, stderr).ConfigureAwait(false) + description);
        }

        return new Result(true, process.ExitCode, await ReadPipes(stdout, stderr).ConfigureAwait(false));
    }

    private static async Task<string> ReadPipes(Task<string> stdout, Task<string> stderr)
    {
        try
        {
            return await stdout.WaitAsync(ReapAfterKill).ConfigureAwait(false) +
                await stderr.WaitAsync(ReapAfterKill).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            return "(the output was still held open by a descendant after the child exited)";
        }
    }

    private static List<string> EnvironmentBlock(IReadOnlyDictionary<string, string?> overrides)
    {
        var variables = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (DictionaryEntry entry in Environment.GetEnvironmentVariables())
        {
            variables[(string)entry.Key] = (string?)entry.Value ?? "";
        }

        foreach (var (name, value) in overrides)
        {
            if (value is null)
            {
                variables.Remove(name);
            }
            else
            {
                variables[name] = value;
            }
        }

        return variables.Select(pair => pair.Key + "=" + pair.Value).ToList();
    }

    private static unsafe nint NativeString(string value, List<nint> allocations)
    {
        var bytes = Encoding.UTF8.GetByteCount(value);
        var memory = (byte*)NativeMemory.Alloc((nuint)bytes + 1);
        allocations.Add((nint)memory);
        Encoding.UTF8.GetBytes(value, new Span<byte>(memory, bytes));
        memory[bytes] = 0;
        return (nint)memory;
    }

    private static unsafe nint NativeStringArray(IReadOnlyList<string> values, List<nint> allocations)
    {
        var array = (nint*)NativeMemory.Alloc((nuint)(values.Count + 1), (nuint)sizeof(nint));
        allocations.Add((nint)array);
        for (var index = 0; index < values.Count; index++)
        {
            array[index] = NativeString(values[index], allocations);
        }

        array[values.Count] = 0;
        return (nint)array;
    }

    private static void Check(int error, string call)
    {
        if (error != 0)
        {
            throw new IOException($"{call} failed: errno {error}");
        }
    }

    // Darwin values.
    private const short PosixSpawnSetProcessGroup = 0x0002;
    private const short PosixSpawnSetSignalDefault = 0x0004;
    private const short PosixSpawnSetSignalMask = 0x0008;
    private const short PosixSpawnCloseOnExecDefault = 0x4000;
    private const int OpenReadOnly = 0x0000;
    private const int OpenWriteOnly = 0x0001;
    private const int OpenTruncate = 0x0400;
    private const int WaitNoHang = 1;
    private const int ErrnoInterrupted = 4;
    private const int SigKill = 9;
    private const int SigStop = 17;

    [DllImport("libc")]
    private static extern unsafe int posix_spawnp(int* pid, byte* file, nint* fileActions, nint* attributes, byte** argv, byte** envp);

    [DllImport("libc")]
    private static extern unsafe int posix_spawnattr_init(nint* attributes);

    [DllImport("libc")]
    private static extern unsafe int posix_spawnattr_destroy(nint* attributes);

    [DllImport("libc")]
    private static extern unsafe int posix_spawnattr_setflags(nint* attributes, short flags);

    [DllImport("libc")]
    private static extern unsafe int posix_spawnattr_setpgroup(nint* attributes, int processGroup);

    [DllImport("libc")]
    private static extern unsafe int posix_spawnattr_setsigdefault(nint* attributes, uint* signals);

    [DllImport("libc")]
    private static extern unsafe int posix_spawnattr_setsigmask(nint* attributes, uint* signals);

    [DllImport("libc")]
    private static extern unsafe int posix_spawn_file_actions_init(nint* actions);

    [DllImport("libc")]
    private static extern unsafe int posix_spawn_file_actions_destroy(nint* actions);

    [DllImport("libc")]
    private static extern unsafe int posix_spawn_file_actions_addopen(nint* actions, int descriptor, byte* path, int flags, ushort mode);

    [DllImport("libc")]
    private static extern unsafe int posix_spawn_file_actions_adddup2(nint* actions, int descriptor, int newDescriptor);

    [DllImport("libc", SetLastError = true)]
    private static extern unsafe int waitpid(int pid, int* status, int options);

    [DllImport("libc", SetLastError = true)]
    private static extern int kill(int pid, int signal);
}
