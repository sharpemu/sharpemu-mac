// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.ShaderCache;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The static precompile after a new build: the units an earlier build finished go last, a
// sample of them first among them, and the sample decides whether the rest are trusted; the
// background threads' class comes from the environment.
public sealed class MetalStaticPrecompileCarryTests
{
    private static StaticShaderJob Job(ulong id) => new(id, StaticShaderKind.Graphics, id, 0, 0, 1, false);

    [Fact]
    public void UnitsNoBuildFinishedGoFirstThenTheSampleThenTheRest()
    {
        var plan = Enumerable.Range(1, 1000).Select(index => Job((ulong)index)).ToList();
        var carried = new HashSet<ulong>(plan.Where(job => job.Id % 4 != 0).Select(job => job.Id));

        var (ordered, start, end) = MetalStaticPrecompile.OrderCarried(plan, carried, 100);

        Assert.Equal(plan.Count, ordered.Count);
        Assert.Equal(plan.Select(job => job.Id).Order(), ordered.Select(job => job.Id).Order());
        Assert.Equal(250, start);
        Assert.Equal(350, end);
        // The fresh units keep their order.
        Assert.Equal(plan.Where(job => !carried.Contains(job.Id)).Select(job => job.Id), ordered.Take(start).Select(job => job.Id));
        Assert.All(ordered.Skip(start), job => Assert.Contains(job.Id, carried));
        // The sample spans the carried units, not their head.
        var sample = ordered.Skip(start).Take(end - start).Select(job => job.Id).ToList();
        Assert.True(sample.Min() < 20 && sample.Max() > 980, $"sample {sample.Min()}..{sample.Max()}");
    }

    [Fact]
    public void FewCarriedUnitsAreTranslatedAsPlainUnits()
    {
        var plan = Enumerable.Range(1, 50).Select(index => Job((ulong)index)).ToList();
        var carried = new HashSet<ulong>(plan.Take(10).Select(job => job.Id));

        var (ordered, start, end) = MetalStaticPrecompile.OrderCarried(plan, carried, 256);

        Assert.Equal(start, end);
        Assert.Equal(40, start);
        Assert.Equal(plan.Skip(10).Concat(plan.Take(10)), ordered);
    }

    [Theory]
    [InlineData(1000, 7)]
    [InlineData(256, 256)]
    [InlineData(257, 256)]
    [InlineData(41253, 256)]
    public void TheSampleHasItsSizeAndKeepsEveryItemOnce(int items, int count)
    {
        var source = Enumerable.Range(0, items).ToList();
        var (sample, rest) = MetalStaticPrecompile.SplitSample(source, count);

        Assert.Equal(count, sample.Count);
        Assert.Equal(items - count, rest.Count);
        Assert.Equal(source, sample.Concat(rest).Order());
        Assert.Equal(0, sample[0]);
    }

    [Theory]
    [InlineData(256, 0, true)]
    [InlineData(256, 2, true)]
    [InlineData(256, 3, false)]
    [InlineData(100, 1, true)]
    [InlineData(100, 2, false)]
    [InlineData(0, 0, false)]
    public void AtMostOneInAHundredChangedTrustsTheRest(int sampled, int changed, bool trusted) =>
        Assert.Equal(trusted, MetalStaticPrecompile.TrustCarried(sampled, changed));

    [Theory]
    [InlineData(null, HostThreadQos.Background)]
    [InlineData("", HostThreadQos.Background)]
    [InlineData("background", HostThreadQos.Background)]
    [InlineData("1", HostThreadQos.Background)]
    [InlineData("Utility", HostThreadQos.Utility)]
    [InlineData("0", HostThreadQos.Utility)]
    public void TheThreadsClassComesFromTheEnvironment(string? value, HostThreadQos expected) =>
        Assert.Equal(expected, MetalStaticPrecompile.QosOf(LiveSwitches.ParsePrecompileQosEnvironment(value)));

    [Fact]
    public void AnUnknownClassIsRefused() =>
        Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParsePrecompileQosEnvironment("turbo"));

    [Fact]
    public void AWorkerTakesALiveClassOnceAndKeepsItWhilePaused()
    {
        var live = LiveSwitches.PrecompileQos;
        var before = live.Value;
        var applied = new List<HostThreadQos>();
        bool Apply(HostThreadQos qos)
        {
            applied.Add(qos);
            return true;
        }

        try
        {
            var current = LiveSwitches.PrecompileQosUtility;
            foreach (var value in new[] { "background", "background", "pause", "utility" })
            {
                live.SetNow(live.Parse(value)!.Value);
                MetalStaticPrecompile.TakeQos(ref current, Apply);
                MetalStaticPrecompile.TakeQos(ref current, Apply);
                Assert.Equal(live.Value, current);
            }
        }
        finally
        {
            live.SetNow(before);
        }

        Assert.Equal([HostThreadQos.Background, HostThreadQos.Utility], applied);
    }
}
