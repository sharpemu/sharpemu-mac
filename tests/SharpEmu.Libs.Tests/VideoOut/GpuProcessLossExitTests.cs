// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Tests.Cpu;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.Libs.Tests.VideoOut;

// Each in a process of its own: the shutdown ends it after a grace period.
public sealed class GpuProcessLossExitTests
{
    [Fact]
    public Task ALostGpuProcessEndsTheRunAsAFailedOne() =>
        ExitsWith(4, "[GPU-SPLIT][ERROR] The GPU process exited unexpectedly.", nameof(ALostGpuProcessEndsTheRunAsAFailedOne), static () => VideoOutExports.NotifyGpuProcessLost("The GPU process exited unexpectedly."));

    [Fact]
    public Task AClosedWindowEndsTheRunAsANormalOne() =>
        ExitsWith(0, "[GPU-SPLIT][INFO]", nameof(AClosedWindowEndsTheRunAsANormalOne), static () =>
        {
            VideoOutExports.NotifyPresentationWindowClosed();
            // The GPU process goes away with its window; that is no failure any more.
            VideoOutExports.NotifyGpuProcessLost("The GPU process exited unexpectedly.");
        });

    private static async Task ExitsWith(int exitCode, string message, string test, Action stop)
    {
        if (Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable) == "1")
        {
            stop();
            Thread.Sleep(TimeSpan.FromSeconds(30));
            throw new TimeoutException("The shutdown did not end the process.");
        }

        var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(GpuProcessLossExitTests), test);
        Assert.True(result.Completed, result.Output);
        Assert.True(result.ExitCode == exitCode, $"exit code {result.ExitCode}, expected {exitCode}\n{result.Output}");
        Assert.Contains(message, result.Output);
        Assert.Equal(exitCode != 0, result.Output.Contains("[GPU-SPLIT][ERROR]", StringComparison.Ordinal));
    }
}
