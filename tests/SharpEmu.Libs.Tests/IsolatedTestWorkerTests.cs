// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Tests.Cpu;
using Xunit;

namespace SharpEmu.Libs.Tests;

// The contract the isolated native tests rely on: the worker runs exactly the named method in a fresh
// process, awaits it, reports a failure by exit code and output, and its report file is the parent's to read.
public sealed class IsolatedTestWorkerTests : IDisposable
{
    private const string ReportVariable = "SHARPEMU_ISOLATED_WORKER_PROBE_REPORT";
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(120);
    private readonly string _report = Path.GetTempFileName();

    public void Dispose() => File.Delete(_report);

    // Probes: public, not tests. Only the worker calls them.
    public async Task AsyncProbe()
    {
        await Task.Delay(50);
        File.WriteAllText(Environment.GetEnvironmentVariable(ReportVariable)!,
            $"async pid={Environment.ProcessId}");
    }

    public static void FailingProbe() => Assert.Fail("the probe failed on purpose");

    [Fact]
    public async Task AWorkerRunsTheOneMethodInAProcessOfItsOwnAndAwaitsIt()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = await Run(nameof(AsyncProbe));
        Assert.True(result.Completed, result.Output);
        Assert.True(result.ExitCode == IsolatedTestWorker.Passed, result.Output);
        Assert.Contains($"[isolated test] Passed {typeof(IsolatedTestWorkerTests).FullName}.{nameof(AsyncProbe)}", result.Output);
        var report = File.ReadAllText(_report);
        Assert.StartsWith("async pid=", report, StringComparison.Ordinal);
        Assert.NotEqual($"async pid={Environment.ProcessId}", report);
        // The worker is not a test run: it does not discover or run the other tests of this assembly.
        Assert.DoesNotContain("Total tests", result.Output, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AFailingMethodFailsTheWorkerWithItsMessage()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = await Run(nameof(FailingProbe));
        Assert.True(result.Completed, result.Output);
        Assert.Equal(IsolatedTestWorker.Failed, result.ExitCode);
        Assert.Contains("the probe failed on purpose", result.Output, StringComparison.Ordinal);
        Assert.Contains($"[isolated test] Failed {typeof(IsolatedTestWorkerTests).FullName}.{nameof(FailingProbe)}", result.Output);
    }

    [Fact]
    public async Task AMethodThatDoesNotExistFailsTheWorker()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = await Run("NoSuchMethod");
        Assert.True(result.Completed, result.Output);
        Assert.Equal(IsolatedTestWorker.Failed, result.ExitCode);
        Assert.Contains(nameof(MissingMethodException), result.Output, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AnEntryWithoutTheWorkerArgumentDoesNothing()
    {
        if (OperatingSystem.IsWindows()) return;
        var result = await SpawnedProcess.RunAsync(IsolatedTestWorker.ResolveDotnetHost(),
            ["exec", typeof(IsolatedTestWorker).Assembly.Location], new Dictionary<string, string?>(), Timeout);
        Assert.True(result.Completed, result.Output);
        Assert.Equal(IsolatedTestWorker.Usage, result.ExitCode);
    }

    private Task<SpawnedProcess.Result> Run(string method) =>
        SpawnedProcess.RunAsync(IsolatedTestWorker.ResolveDotnetHost(),
            IsolatedTestWorker.Arguments(typeof(IsolatedTestWorkerTests), method),
            new Dictionary<string, string?> { [ReportVariable] = _report }, Timeout);
}
