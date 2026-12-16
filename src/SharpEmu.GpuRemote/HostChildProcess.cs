// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace SharpEmu.GpuRemote;

/// <summary>What <see cref="HostChildProcess"/> starts and how.</summary>
public sealed class HostChildProcessStartInfo
{
    public HostChildProcessStartInfo(string fileName, IReadOnlyList<string>? arguments = null)
    {
        FileName = fileName;
        Arguments = arguments ?? [];
    }

    /// <summary>A path, or a name looked up on PATH when it has no slash.</summary>
    public string FileName { get; }

    public IReadOnlyList<string> Arguments { get; }

    /// <summary>Applied to this process's environment: a null value removes the variable.</summary>
    public IReadOnlyDictionary<string, string?>? EnvironmentChanges { get; init; }

    /// <summary>
    /// The child's stdout and stderr, together, come back from <see cref="HostChildProcess.ReadOutput"/>; its
    /// stdin is /dev/null. Otherwise the child shares this process's stdin, stdout and stderr.
    /// </summary>
    public bool CaptureOutput { get; init; }

    /// <summary>
    /// The child leads a process group of its own, so <see cref="HostChildProcess.Kill"/> also takes down the
    /// processes it started. Off: it stays in this process's group (a terminal's Ctrl+C reaches it too) and
    /// <see cref="HostChildProcess.Kill"/> kills the child alone.
    /// </summary>
    public bool OwnProcessGroup { get; init; } = true;

    /// <summary>macOS: start the arm64 slice of a universal binary even from a process Rosetta translates.</summary>
    public bool PreferArm64 { get; init; }
}

/// <summary>The outcome of <see cref="HostChildProcess.Run"/>.</summary>
public sealed record HostChildProcessResult(bool Completed, int ExitCode, string Output);

/// <summary>
/// Starts child processes without <c>fork</c> on macOS, where SharpEmu runs as an x86-64 process under Rosetta.
/// </summary>
/// <remarks>
/// <para>.NET 10's <see cref="Process"/> starts children with <c>fork</c> + <c>execve</c> on macOS. Under Rosetta a
/// <c>fork</c> can deadlock for good against the GC's process-wide barrier (FlushProcessWriteBuffers calls
/// <c>thread_get_state</c> on every thread; dotnet/runtime#89272, #133797): the forking thread never returns,
/// the GC never finishes suspending, and every managed thread waits for it. An x64 test host froze that way with
/// no CPU for over ten minutes. <c>posix_spawn</c> does not fork. Other systems keep <see cref="Process"/>.</para>
///
/// <para>On macOS the child starts with every signal at its default disposition and none blocked, and with no
/// descriptor of this process but stdin, stdout and stderr (<c>POSIX_SPAWN_CLOEXEC_DEFAULT</c>). Captured output
/// goes to a file, so no descendant left holding it can keep a caller waiting. The runtime only reaps children it
/// started itself: a child started here is reaped by <see cref="WaitForExit(TimeSpan?)"/> or
/// <see cref="HasExited"/>, so wait for every child that is started.</para>
/// </remarks>
public sealed class HostChildProcess : IDisposable
{
    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(20);
    private static readonly TimeSpan ReapAfterKill = TimeSpan.FromSeconds(10);

    private readonly Process? _process;
    private readonly string? _outputPath;
    private readonly bool _ownProcessGroup;
    private readonly Task<string>? _stdout;
    private readonly Task<string>? _stderr;
    private readonly object _reapLock = new();
    private int _exitCode;
    private volatile bool _reaped;

    private HostChildProcess(int id, string? outputPath, bool ownProcessGroup)
    {
        Id = id;
        _outputPath = outputPath;
        _ownProcessGroup = ownProcessGroup;
    }

    private HostChildProcess(Process process, bool captured)
    {
        _process = process;
        Id = process.Id;
        if (captured)
        {
            _stdout = process.StandardOutput.ReadToEndAsync();
            _stderr = process.StandardError.ReadToEndAsync();
        }
    }

    public int Id { get; }

    /// <summary>Starts the child. A start the system refuses (missing file, sandbox) throws <see cref="Win32Exception"/>.</summary>
    public static HostChildProcess Start(HostChildProcessStartInfo startInfo)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return StartWithProcess(startInfo);
        }

        var outputPath = startInfo.CaptureOutput ? Path.GetTempFileName() : null;
        try
        {
            var pid = Spawn(startInfo, EnvironmentBlock(startInfo.EnvironmentChanges), outputPath);
            return new HostChildProcess(pid, outputPath, startInfo.OwnProcessGroup);
        }
        catch
        {
            if (outputPath is not null) File.Delete(outputPath);
            throw;
        }
    }

    /// <summary>Starts the child, waits up to <paramref name="timeout"/>, and kills it if it is still running then.</summary>
    public static HostChildProcessResult Run(HostChildProcessStartInfo startInfo, TimeSpan timeout)
    {
        using var child = Start(startInfo);
        if (child.WaitForExit(timeout))
        {
            return new HostChildProcessResult(true, child.ExitCode, child.ReadOutput());
        }

        child.Kill();
        return new HostChildProcessResult(false, -1, child.ReadOutput());
    }

    /// <summary>
    /// As <see cref="Run"/>, without holding a thread while it waits. <paramref name="describeBeforeKill"/> gets the
    /// pid of a child still running at the deadline, before it is killed, and its text ends the output.
    /// </summary>
    public static async Task<HostChildProcessResult> RunAsync(
        HostChildProcessStartInfo startInfo, TimeSpan timeout, Func<int, Task<string>>? describeBeforeKill = null)
    {
        using var child = Start(startInfo);
        if (await child.WaitForExitAsync(timeout).ConfigureAwait(false))
        {
            return new HostChildProcessResult(true, child.ExitCode, child.ReadOutput());
        }

        var description = describeBeforeKill is null ? "" : await describeBeforeKill(child.Id).ConfigureAwait(false);
        child.Kill();
        return new HostChildProcessResult(false, -1, child.ReadOutput() + description);
    }

    /// <summary>
    /// Starts a child the caller reaps itself (with <c>waitpid</c>) and returns its pid. macOS only; this is what
    /// <see cref="GpuProcessLauncher"/> starts the GPU host with.
    /// </summary>
    internal static int SpawnUnmanaged(HostChildProcessStartInfo startInfo, IReadOnlyList<string> environment) =>
        Spawn(startInfo, environment, outputPath: null);

    public bool HasExited => _process?.HasExited ?? TryReap();

    /// <summary>The exit status, or 128 + the signal number for a child a signal ended.</summary>
    public int ExitCode
    {
        get
        {
            if (_process is not null) return _process.ExitCode;
            if (!_reaped) throw new InvalidOperationException("The child has not exited.");
            return _exitCode;
        }
    }

    /// <summary>Waits for the child to exit; null waits as long as it takes. False when it is still running.</summary>
    public bool WaitForExit(TimeSpan? timeout = null)
    {
        if (_process is not null)
        {
            return timeout is { } limit ? _process.WaitForExit(limit) : WaitForever(_process);
        }

        // Polled rather than a blocking waitpid, so another thread may ask HasExited or Kill meanwhile.
        var clock = Stopwatch.StartNew();
        while (!HasExited)
        {
            if (timeout is { } limit && clock.Elapsed >= limit) return false;
            Thread.Sleep(PollInterval);
        }

        return true;
    }

    public async Task<bool> WaitForExitAsync(TimeSpan timeout)
    {
        if (_process is not null)
        {
            try
            {
                await _process.WaitForExitAsync().WaitAsync(timeout).ConfigureAwait(false);
                return true;
            }
            catch (TimeoutException)
            {
                return false;
            }
        }

        var clock = Stopwatch.StartNew();
        while (!HasExited)
        {
            if (clock.Elapsed >= timeout) return false;
            await Task.Delay(PollInterval).ConfigureAwait(false);
        }

        return true;
    }

    /// <summary>Kills the child (with its process group when it has its own) and reaps it. Nothing if it has exited.</summary>
    public void Kill()
    {
        if (_process is not null)
        {
            try
            {
                if (!_process.HasExited) _process.Kill(entireProcessTree: true);
                _process.WaitForExit(ReapAfterKill);
            }
            catch (InvalidOperationException)
            {
                // Exited between the check and the kill.
            }

            return;
        }

        if (HasExited) return;
        // Signalled before it is reaped, so neither its pid nor its group id can have been reused yet. The
        // tree kill (no fork in it) also takes children that left the group, or a child that shares ours.
        if (_ownProcessGroup) _ = RemoteNative.kill(-Id, RemoteNative.SIGKILL);
        try
        {
            using var running = Process.GetProcessById(Id);
            running.Kill(entireProcessTree: true);
        }
        catch (Exception exception) when (exception is ArgumentException or InvalidOperationException or Win32Exception)
        {
            // Already gone.
        }

        _ = RemoteNative.kill(Id, RemoteNative.SIGKILL);
        var clock = Stopwatch.StartNew();
        while (!HasExited && clock.Elapsed < ReapAfterKill)
        {
            Thread.Sleep(PollInterval);
        }
    }

    /// <summary>The captured stdout and stderr so far (the whole of them once the child has exited).</summary>
    public string ReadOutput()
    {
        if (_process is not null)
        {
            if (_stdout is null || _stderr is null) return "";
            try
            {
                return _stdout.WaitAsync(ReapAfterKill).GetAwaiter().GetResult() +
                    _stderr.WaitAsync(ReapAfterKill).GetAwaiter().GetResult();
            }
            catch (TimeoutException)
            {
                return "(the output was still held open by a descendant after the child exited)";
            }
        }

        if (_outputPath is null) return "";
        try
        {
            using var stream = new FileStream(_outputPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream);
            return reader.ReadToEnd();
        }
        catch (IOException exception)
        {
            return $"(output not read: {exception.Message})";
        }
    }

    /// <summary>Releases the captured output. A child still running is left running, as with <see cref="Process"/>.</summary>
    public void Dispose()
    {
        _process?.Dispose();
        if (_outputPath is not null)
        {
            try
            {
                File.Delete(_outputPath);
            }
            catch (IOException)
            {
            }
        }
    }

    private unsafe bool TryReap()
    {
        lock (_reapLock)
        {
            if (_reaped) return true;
            int status;
            int result;
            do
            {
                result = RemoteNative.waitpid(Id, &status, RemoteNative.WNOHANG);
            }
            while (result < 0 && Marshal.GetLastPInvokeError() == RemoteNative.EINTR);

            if (result == Id)
            {
                var signal = status & 0x7F;
                _exitCode = signal == 0 ? (status >> 8) & 0xFF : 128 + signal;
                _reaped = true;
                return true;
            }

            if (result < 0)
            {
                throw new Win32Exception(Marshal.GetLastPInvokeError(), $"waitpid({Id})");
            }

            return false;
        }
    }

    private static bool WaitForever(Process process)
    {
        process.WaitForExit();
        return true;
    }

    private static HostChildProcess StartWithProcess(HostChildProcessStartInfo startInfo)
    {
        var start = new ProcessStartInfo(startInfo.FileName)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = startInfo.CaptureOutput,
            RedirectStandardOutput = startInfo.CaptureOutput,
            RedirectStandardError = startInfo.CaptureOutput,
        };
        foreach (var argument in startInfo.Arguments) start.ArgumentList.Add(argument);
        foreach (var (name, value) in startInfo.EnvironmentChanges ?? new Dictionary<string, string?>())
        {
            start.Environment[name] = value;
        }

        var process = Process.Start(start) ?? throw new Win32Exception($"{startInfo.FileName} did not start.");
        if (startInfo.CaptureOutput) process.StandardInput.Close();
        return new HostChildProcess(process, startInfo.CaptureOutput);
    }

    private static List<string> EnvironmentBlock(IReadOnlyDictionary<string, string?>? changes)
    {
        var variables = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (DictionaryEntry entry in Environment.GetEnvironmentVariables())
        {
            variables[(string)entry.Key] = (string?)entry.Value ?? "";
        }

        foreach (var (name, value) in changes ?? new Dictionary<string, string?>())
        {
            if (value is null) variables.Remove(name);
            else variables[name] = value;
        }

        return variables.Select(pair => pair.Key + "=" + pair.Value).ToList();
    }

    private static unsafe int Spawn(HostChildProcessStartInfo startInfo, IReadOnlyList<string> environment, string? outputPath)
    {
        var allocations = new List<nint>();
        nint attributes = 0;
        nint actions = 0;
        var attributesReady = false;
        var actionsReady = false;
        try
        {
            var argv = NativeStringArray([startInfo.FileName, .. startInfo.Arguments], allocations);
            var envp = NativeStringArray(environment, allocations);
            var file = NativeString(startInfo.FileName, allocations);

            Check(RemoteNative.posix_spawnattr_init(&attributes), "posix_spawnattr_init");
            attributesReady = true;
            Check(RemoteNative.posix_spawn_file_actions_init(&actions), "posix_spawn_file_actions_init");
            actionsReady = true;

            var flags = (short)(RemoteNative.POSIX_SPAWN_SETSIGDEF | RemoteNative.POSIX_SPAWN_SETSIGMASK |
                RemoteNative.POSIX_SPAWN_CLOEXEC_DEFAULT);
            if (startInfo.OwnProcessGroup)
            {
                flags |= RemoteNative.POSIX_SPAWN_SETPGROUP;
                Check(RemoteNative.posix_spawnattr_setpgroup(&attributes, 0), "posix_spawnattr_setpgroup");
            }

            Check(RemoteNative.posix_spawnattr_setflags(&attributes, flags), "posix_spawnattr_setflags");
            var defaults = ~((1u << (RemoteNative.SIGKILL - 1)) | (1u << (RemoteNative.SIGSTOP - 1)));
            Check(RemoteNative.posix_spawnattr_setsigdefault(&attributes, &defaults), "posix_spawnattr_setsigdefault");
            var mask = 0u;
            Check(RemoteNative.posix_spawnattr_setsigmask(&attributes, &mask), "posix_spawnattr_setsigmask");

            if (startInfo.PreferArm64)
            {
                var cpuType = RemoteNative.CPU_TYPE_ARM64;
                var cpuSubtype = RemoteNative.CPU_SUBTYPE_ANY;
                nuint copied = 0;
                Check(RemoteNative.posix_spawnattr_setarchpref_np(&attributes, 1, &cpuType, &cpuSubtype, &copied),
                    "posix_spawnattr_setarchpref_np");
            }

            if (outputPath is null)
            {
                for (var descriptor = 0; descriptor <= 2; descriptor++)
                {
                    Check(RemoteNative.posix_spawn_file_actions_addinherit_np(&actions, descriptor),
                        "posix_spawn_file_actions_addinherit_np");
                }
            }
            else
            {
                var devNull = NativeString("/dev/null", allocations);
                var output = NativeString(outputPath, allocations);
                Check(RemoteNative.posix_spawn_file_actions_addopen(&actions, 0, (byte*)devNull, RemoteNative.O_RDONLY, 0),
                    "posix_spawn_file_actions_addopen");
                Check(RemoteNative.posix_spawn_file_actions_addopen(&actions, 1, (byte*)output,
                    RemoteNative.O_WRONLY | RemoteNative.O_TRUNC, 0), "posix_spawn_file_actions_addopen");
                Check(RemoteNative.posix_spawn_file_actions_adddup2(&actions, 1, 2), "posix_spawn_file_actions_adddup2");
            }

            int pid;
            var error = RemoteNative.posix_spawnp(&pid, (byte*)file, &actions, &attributes, (byte**)argv, (byte**)envp);
            if (error != 0)
            {
                throw new Win32Exception(error, $"posix_spawn {startInfo.FileName} failed: errno {error}");
            }

            return pid;
        }
        finally
        {
            if (actionsReady) _ = RemoteNative.posix_spawn_file_actions_destroy(&actions);
            if (attributesReady) _ = RemoteNative.posix_spawnattr_destroy(&attributes);
            foreach (var allocation in allocations)
            {
                NativeMemory.Free((void*)allocation);
            }
        }
    }

    private static void Check(int error, string call)
    {
        if (error != 0)
        {
            throw new Win32Exception(error, $"{call} failed: errno {error}");
        }
    }

    private static unsafe nint NativeStringArray(IReadOnlyList<string> values, List<nint> allocations)
    {
        var array = (byte**)NativeMemory.AllocZeroed((nuint)(values.Count + 1), (nuint)sizeof(nint));
        allocations.Add((nint)array);
        for (var index = 0; index < values.Count; index++)
        {
            array[index] = (byte*)NativeString(values[index], allocations);
        }

        return (nint)array;
    }

    private static unsafe nint NativeString(string value, List<nint> allocations)
    {
        var bytes = RemoteNative.NullTerminated(value);
        var native = (byte*)NativeMemory.Alloc((nuint)bytes.Length);
        allocations.Add((nint)native);
        bytes.CopyTo(new Span<byte>(native, bytes.Length));
        return (nint)native;
    }
}
