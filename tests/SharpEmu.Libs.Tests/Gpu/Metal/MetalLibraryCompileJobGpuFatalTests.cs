// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Metal;

/// <summary>
/// A queued library compile run inline by a speculative caller (GpuFatal.Speculatively) runs with the scope cleared: its
/// failure is a real fatal, as on a pool thread, and the job's task keeps that, not an abandoned failure; the caller's
/// scope is back when it returns.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class MetalLibraryCompileJobGpuFatalTests
{
    [Fact]
    public void AJobRunInsideASpeculativeScopeFailsForRealAndLeavesTheScopeAsItWas()
    {
        using var fatal = new FatalScope();
        bool? speculativeInside = null;
        var job = new MetalLibraryCompilePool.Job(() =>
        {
            speculativeInside = GpuFatal.IsSpeculative;
            throw GpuFatal.Fatal("The library compile failed.");
        });

        var (ran, speculativeAfter) = GpuFatal.Speculatively(() => (job.TryRun(), GpuFatal.IsSpeculative));

        Assert.True(ran);
        Assert.False(speculativeInside);
        Assert.True(speculativeAfter);
        Assert.False(GpuFatal.IsSpeculative);
        Assert.Equal(["The library compile failed."], fatal.Messages);
        Assert.True(job.Task.IsFaulted);
        Assert.IsType<SchedulerFatalException>(job.Task.Exception!.InnerException);
    }
}
