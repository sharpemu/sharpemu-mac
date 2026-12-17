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
    /// With <see cref="CaptureOutput"/>: stderr is captured on its own and comes back from
    /// <see cref="HostChildProcess.ReadError"/>, and <see cref="HostChildProcess.ReadOutput"/> returns stdout alone.
    /// </summary>
    public bool SeparateStandardError { get; init; }

    /// <summary>The child's working directory; null keeps this process's.</summary>
    public string? WorkingDirectory { get; init; }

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
/// <para>.NET 10's <see cref="Process"/> starts children with <c>fork</c> + <c>execve</c> on macOS. Under Rosetta the
/// GC's process-wide barrier (FlushProcessWriteBuffers, <c>thread_get_state</c> on every thread) can stall for
/// good and freeze the process (<see cref="RosettaSafeFlush"/> replaces it), and a thread suspension that overlaps
/// a <c>fork</c> freezes it too, with or without that replacement (dotnet/runtime#89272, #133797). RosettaSafeFlush's
/// fork guard makes every fork wait for the suspensions it makes, but the runtime suspends threads in other
/// places as well, so the x86-64 emulator does not fork at all where it can avoid it: <c>posix_spawn</c> does not
/// fork, and runs no atfork handlers. Other systems keep <see cref="Process"/>.</para>
///
/// <para>On macOS the child starts as Process.Start starts it: a signal this process handles is at its default, an
/// ignored one stays ignored, and the calling thread's signal mask is kept. It gets no descriptor of this process
/// but stdin, stdout and stderr (<c>POSIX_SPAWN_CLOEXEC_DEFAULT</c>). Captured output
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
    private readonly string? _errorPath;
    private readonly bool _ownProcessGroup;
    private readonly bool _separateError;
    private readonly Task<string>? _stdout;
    private readonly Task<string>? _stderr;
    private readonly object _reapLock = new();
    private int _exitCode;
    private volatile bool _reaped;

    private HostChildProcess(int id, string? outputPath, string? errorPath, bool ownProcessGroup)
    {
        Id = id;
        _outputPath = outputPath;
        _errorPath = errorPath;
        _separateError = errorPath is not null;
        _ownProcessGroup = ownProcessGroup;
    }

    private HostChildProcess(Process process, bool captured, bool separateError)
    {
        _process = process;
        Id = process.Id;
        _separateError = captured && separateError;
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

        string? outputPath = null;
        string? errorPath = null;
        try
        {
            outputPath = startInfo.CaptureOutput ? Path.GetTempFileName() : null;
            errorPath = startInfo.CaptureOutput && startInfo.SeparateStandardError ? Path.GetTempFileName() : null;
            var pid = Spawn(startInfo, EnvironmentBlock(startInfo.EnvironmentChanges), outputPath, errorPath);
            return new HostChildProcess(pid, outputPath, errorPath, startInfo.OwnProcessGroup);
        }
        catch
        {
            if (outputPath is not null) File.Delete(outputPath);
            if (errorPath is not null) File.Delete(errorPath);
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

        var description = "";
        try
        {
            description = describeBeforeKill is null ? "" : await describeBeforeKill(child.Id).ConfigureAwait(false);
        }
        finally
        {
            // Also when the description fails: a child past its deadline is never left running.
            child.Kill();
        }

        return new HostChildProcessResult(false, -1, child.ReadOutput() + description);
    }

    /// <summary>
    /// Starts a child the caller reaps itself (with <c>waitpid</c>) and returns its pid. macOS only; this is what
    /// <see cref="GpuProcessLauncher"/> starts the GPU host with.
    /// </summary>
    internal static int SpawnUnmanaged(HostChildProcessStartInfo startInfo, IReadOnlyList<string> environment) =>
        Spawn(startInfo, environment, outputPath: null, errorPath: null);

    public bool HasExited => _process?.HasExited ?? TryReap();

    /// <summary>
    /// The exit status, or 128 + the signal number for a child a signal ended. -1 when the child has exited but
    /// its status went to another reaper (<c>waitpid</c> reported ECHILD, as with an inherited SIGCHLD=SIG_IGN).
    /// </summary>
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

        // Under the reap lock: no other thread can reap the child between the check and the signals, so neither
        // its pid nor its group id can have been reused by then. The tree kill (no fork in it) also takes
        // children that left the group, or a child that shares ours.
        lock (_reapLock)
        {
            if (HasExited) return;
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
        }

        var clock = Stopwatch.StartNew();
        while (!HasExited && clock.Elapsed < ReapAfterKill)
        {
            Thread.Sleep(PollInterval);
        }
    }

    /// <summary>
    /// The captured stdout and stderr so far (the whole of them once the child has exited); stdout alone with
    /// <see cref="HostChildProcessStartInfo.SeparateStandardError"/>.
    /// </summary>
    public string ReadOutput()
    {
        if (_process is not null)
        {
            return _separateError ? ReadStream(_stdout) : ReadStream(_stdout) + ReadStream(_stderr);
        }

        return ReadFile(_outputPath);
    }

    /// <summary>The captured stderr with <see cref="HostChildProcessStartInfo.SeparateStandardError"/>; otherwise "".</summary>
    public string ReadError()
    {
        if (!_separateError) return "";
        return _process is not null ? ReadStream(_stderr) : ReadFile(_errorPath);
    }

    private static string ReadStream(Task<string>? stream)
    {
        if (stream is null) return "";
        try
        {
            return stream.WaitAsync(ReapAfterKill).GetAwaiter().GetResult();
        }
        catch (TimeoutException)
        {
            return "(the output was still held open by a descendant after the child exited)";
        }
    }

    private static string ReadFile(string? path)
    {
        if (path is null) return "";
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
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
        foreach (var path in new[] { _outputPath, _errorPath })
        {
            if (path is null) continue;
            try
            {
                File.Delete(path);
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
                var error = Marshal.GetLastPInvokeError();
                if (error == RemoteNative.ECHILD)
                {
                    // Someone else took the status (an inherited SIGCHLD=SIG_IGN reaps automatically): the child
                    // is gone, its exit code is not known.
                    _exitCode = -1;
                    _reaped = true;
                    return true;
                }

                throw new Win32Exception(error, $"waitpid({Id})");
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
        if (startInfo.WorkingDirectory is not null) start.WorkingDirectory = startInfo.WorkingDirectory;
        foreach (var argument in startInfo.Arguments) start.ArgumentList.Add(argument);
        foreach (var (name, value) in startInfo.EnvironmentChanges ?? new Dictionary<string, string?>())
        {
            start.Environment[name] = value;
        }

        var process = Process.Start(start) ?? throw new Win32Exception($"{startInfo.FileName} did not start.");
        if (startInfo.CaptureOutput) process.StandardInput.Close();
        return new HostChildProcess(process, startInfo.CaptureOutput, startInfo.SeparateStandardError);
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

    private static unsafe int Spawn(HostChildProcessStartInfo startInfo, IReadOnlyList<string> environment, string? outputPath,
        string? errorPath)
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

            // As Process.Start: a signal this process handles starts at its default in the child (exec would reset
            // it anyway), an ignored one stays ignored (nohup's SIGHUP), and the child gets the calling thread's mask.
            var flags = (short)(RemoteNative.POSIX_SPAWN_SETSIGDEF | RemoteNative.POSIX_SPAWN_SETSIGMASK |
                RemoteNative.POSIX_SPAWN_CLOEXEC_DEFAULT);
            if (startInfo.OwnProcessGroup)
            {
                flags |= RemoteNative.POSIX_SPAWN_SETPGROUP;
                Check(RemoteNative.posix_spawnattr_setpgroup(&attributes, 0), "posix_spawnattr_setpgroup");
            }

            Check(RemoteNative.posix_spawnattr_setflags(&attributes, flags), "posix_spawnattr_setflags");
            var defaults = HandledSignals();
            Check(RemoteNative.posix_spawnattr_setsigdefault(&attributes, &defaults), "posix_spawnattr_setsigdefault");
            var mask = 0u;
            Check(RemoteNative.pthread_sigmask(RemoteNative.SIG_BLOCK, null, &mask), "pthread_sigmask");
            Check(RemoteNative.posix_spawnattr_setsigmask(&attributes, &mask), "posix_spawnattr_setsigmask");

            if (startInfo.PreferArm64)
            {
                var cpuType = RemoteNative.CPU_TYPE_ARM64;
                var cpuSubtype = RemoteNative.CPU_SUBTYPE_ANY;
                nuint copied = 0;
                Check(RemoteNative.posix_spawnattr_setarchpref_np(&attributes, 1, &cpuType, &cpuSubtype, &copied),
                    "posix_spawnattr_setarchpref_np");
            }

            if (startInfo.WorkingDirectory is not null)
            {
                var directory = NativeString(startInfo.WorkingDirectory, allocations);
                Check(RemoteNative.posix_spawn_file_actions_addchdir_np(&actions, (byte*)directory),
                    "posix_spawn_file_actions_addchdir_np");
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
                if (errorPath is null)
                {
                    Check(RemoteNative.posix_spawn_file_actions_adddup2(&actions, 1, 2), "posix_spawn_file_actions_adddup2");
                }
                else
                {
                    var error = NativeString(errorPath, allocations);
                    Check(RemoteNative.posix_spawn_file_actions_addopen(&actions, 2, (byte*)error,
                        RemoteNative.O_WRONLY | RemoteNative.O_TRUNC, 0), "posix_spawn_file_actions_addopen");
                }
            }

            int pid;
            // A path is used as given; only a bare name is looked up on PATH (as execvp, with libc's PATH).
            var spawnError = startInfo.FileName.Contains('/')
                ? RemoteNative.posix_spawn(&pid, (byte*)file, &actions, &attributes, (byte**)argv, (byte**)envp)
                : RemoteNative.posix_spawnp(&pid, (byte*)file, &actions, &attributes, (byte**)argv, (byte**)envp);
            if (spawnError != 0)
            {
                throw new Win32Exception(spawnError, $"posix_spawn {startInfo.FileName} failed: errno {spawnError}");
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

    /// <summary>
    /// The signals this process has a handler for: what Process.Start resets in its child. SIG_IGN and SIG_DFL are
    /// kept as they are; SIGKILL and SIGSTOP cannot be changed.
    /// </summary>
    internal static unsafe uint HandledSignals()
    {
        var handled = 0u;
        for (var signal = 1; signal < RemoteNative.NSIG; signal++)
        {
            if (signal is RemoteNative.SIGKILL or RemoteNative.SIGSTOP) continue;
            RemoteNative.SigAction current;
            if (RemoteNative.sigaction(signal, null, &current) == 0 &&
                current.Handler != RemoteNative.SIG_DFL && current.Handler != RemoteNative.SIG_IGN)
            {
                handled |= 1u << (signal - 1);
            }
        }

        return handled;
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
