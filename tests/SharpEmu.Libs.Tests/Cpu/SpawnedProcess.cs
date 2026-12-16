// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.GpuRemote;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Runs a child process to completion or to a deadline from the test host, through the product's
/// <see cref="HostChildProcess"/>: never with <c>fork</c> on macOS, where an x64 test host under Rosetta can
/// deadlock for good against a GC while it forks (dotnet/runtime#89272). Output is captured; at the deadline the
/// child is described, then killed with its process group.
/// </summary>
internal static class SpawnedProcess
{
    internal sealed record Result(bool Completed, int ExitCode, string Output);

    public static async Task<Result> RunAsync(
        string fileName,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string?> environment,
        TimeSpan timeout,
        Func<int, Task<string>>? describeBeforeKill = null)
    {
        var result = await HostChildProcess.RunAsync(
            new HostChildProcessStartInfo(fileName, arguments) { EnvironmentChanges = environment, CaptureOutput = true },
            timeout,
            describeBeforeKill);
        return new Result(result.Completed, result.ExitCode, result.Output);
    }

    /// <summary>Blocking form for the tests that are not async.</summary>
    public static Result Run(
        string fileName,
        IReadOnlyList<string> arguments,
        TimeSpan timeout,
        IReadOnlyDictionary<string, string?>? environment = null)
    {
        var result = HostChildProcess.Run(
            new HostChildProcessStartInfo(fileName, arguments) { EnvironmentChanges = environment, CaptureOutput = true },
            timeout);
        return new Result(result.Completed, result.ExitCode, result.Output);
    }
}
