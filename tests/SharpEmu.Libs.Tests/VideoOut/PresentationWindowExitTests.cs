// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Tests.Cpu;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.Libs.Tests.VideoOut;

// In a process of its own: the shutdown ends it after a grace period.
public sealed class PresentationWindowExitTests
{
    [Fact]
    public Task AClosedWindowEndsTheRunAsANormalOne() =>
        ExitsWith(0, nameof(AClosedWindowEndsTheRunAsANormalOne), VideoOutExports.NotifyPresentationWindowClosed);

    [Fact]
    public Task AFailureReportedBeforeTheWindowClosesEndsTheRunAsAFailedOne() =>
        ExitsWith(4, nameof(AFailureReportedBeforeTheWindowClosesEndsTheRunAsAFailedOne), static () =>
        {
            SharpEmu.HLE.HostSessionControl.ReportFailure("The GPU device was lost.");
            VideoOutExports.NotifyPresentationWindowClosed();
        });

    private static async Task ExitsWith(int exitCode, string test, Action stop)
    {
        if (Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable) == "1")
        {
            stop();
            Thread.Sleep(TimeSpan.FromSeconds(30));
            throw new TimeoutException("The shutdown did not end the process.");
        }

        var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(PresentationWindowExitTests), test);
        Assert.True(result.Completed, result.Output);
        Assert.True(result.ExitCode == exitCode, $"exit code {result.ExitCode}, expected {exitCode}\n{result.Output}");
    }
}
