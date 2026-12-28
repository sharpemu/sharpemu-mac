// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

// What the guest stall watchdog reads of the GPU side: when it last did a piece of work, and the compiles it runs.
public sealed class GuestGpuProgressTests
{
    [Fact]
    public void ASideThatDidNothingHasNoProgress()
    {
        var progress = new GuestGpuProgress();
        var sample = progress.Sample();
        Assert.Equal(new GuestGpuProgressState(sample.SampledAt, 0, 0, 0), sample);
        Assert.Equal(0, sample.LastProgress);
    }

    [Fact]
    public void WorkIsDatedByTheSampleThatFindsItAndAgesFromThere()
    {
        var progress = new GuestGpuProgress();
        progress.Advance();
        var before = Stopwatch.GetTimestamp();
        var found = progress.Sample();
        Assert.InRange(found.LastWork, before, Stopwatch.GetTimestamp());

        // Nothing done since: the date stands.
        Thread.Sleep(5);
        var later = progress.Sample();
        Assert.True(later.SampledAt > found.SampledAt);
        Assert.Equal(found.LastWork, later.LastWork);
        Assert.Equal(found.LastWork, later.LastProgress);

        progress.Advance();
        Assert.True(progress.Sample().LastWork > found.LastWork);
    }

    [Fact]
    public void ACompileIsProgressWhileItRunsAndItsEndIsDated()
    {
        var progress = new GuestGpuProgress();
        var before = Stopwatch.GetTimestamp();
        var outer = progress.BeginCompile();
        var inner = progress.BeginCompile();
        inner.Dispose();
        var running = progress.Sample();
        Assert.Equal(1, running.Compiles);
        Assert.InRange(running.CompilingSince, before, Stopwatch.GetTimestamp());
        // As of the sample, however long it runs.
        Assert.Equal(running.SampledAt, running.LastProgress);
        var minuteOn = running with { SampledAt = running.LastWork + (60 * Stopwatch.Frequency) };
        Assert.Equal(minuteOn.SampledAt, minuteOn.LastProgress);

        var ending = Stopwatch.GetTimestamp();
        outer.Dispose();
        var ended = progress.Sample();
        Assert.Equal(0, ended.Compiles);
        Assert.Equal(0, ended.CompilingSince);
        Assert.InRange(ended.LastProgress, ending, Stopwatch.GetTimestamp());
    }

    // A compile that hangs, or that nobody ended, must not turn the watchdog off for good.
    [Fact]
    public void ACompileStopsCountingOnceNothingHasFinishedForTheLimit()
    {
        var limit = (long)(GuestGpuProgressState.CompileLimit.TotalSeconds * Stopwatch.Frequency);
        var hung = new GuestGpuProgressState(SampledAt: 1000 + limit, LastWork: 100, Compiles: 1, CompilingSince: 1000);
        Assert.Equal(1000 + limit, hung.LastProgress);
        Assert.Equal(1000 + limit, (hung with { SampledAt = 1000 + (3 * limit) }).LastProgress);

        // Another one finished meanwhile: the limit counts from there.
        Assert.Equal(1000 + (2 * limit), (hung with { SampledAt = 1000 + (3 * limit), LastWork = 1000 + limit }).LastProgress);
    }

    // A process that stopped publishing leaves its last state behind, a compile running in it.
    [Fact]
    public void ACompileCountsUpToTheSampleThatSawItAndNoFurther()
    {
        var frozen = new GuestGpuProgressState(SampledAt: 5000, LastWork: 100, Compiles: 1, CompilingSince: 1000);
        Assert.Equal(5000, frozen.LastProgress);
        // Read while another thread was changing it.
        Assert.Equal(5000, (frozen with { CompilingSince = 0 }).LastProgress);
    }

    [Fact]
    public void TheLogLineSaysWhatRunsOrHowLongAgoAnythingDid()
    {
        var second = Stopwatch.Frequency;
        Assert.Equal("no GPU work done yet", default(GuestGpuProgressState).Describe(second));
        Assert.Equal("last GPU work done 2.5 s ago", new GuestGpuProgressState(second * 3, second, 0, 0).Describe(second * 7 / 2));
        var running = new GuestGpuProgressState(second * 13, second, 2, second);
        Assert.Equal("shader compiles running or waited for: 2, for 12.0 s", running.Describe(second * 13));
        // When compiles stop counting.
        Assert.Equal("shader compiles running or waited for: 2, for 400.0 s, taken for hung as nothing has finished for 400.0 s",
            (running with { SampledAt = second * 401 }).Describe(second * 401));
    }
}
