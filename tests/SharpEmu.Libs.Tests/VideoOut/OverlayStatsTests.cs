// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.Libs.Tests.VideoOut;

public sealed class OverlayStatsTests
{
    private const ulong GiB = 1UL << 30;
    private const ulong MiB = 1UL << 20;

    [Theory]
    [InlineData(1.0, 1.0, 10, 10.0)]
    [InlineData(2.0, 1.0, 10, 20.0)]
    [InlineData(5.0, 1.0, 10, 50.0)]
    [InlineData(0.0, 1.0, 10, 0.0)]
    [InlineData(1.0, 0.0, 10, 0.0)]
    [InlineData(-1.0, 1.0, 10, 0.0)]
    [InlineData(50.0, 1.0, 10, 100.0)]
    public void CpuPercentIsShareOfWholeMachine(double cpuSeconds, double wallSeconds, int cores, double expected)
    {
        Assert.Equal(expected, OverlayResourceSampler.CpuPercentOfMachine(cpuSeconds, wallSeconds, cores), 9);
    }

    [Fact]
    public void TheSamplerUsesTheCpuTimeOfEachWindow()
    {
        var cpu = 100.0;
        var sampler = new OverlayResourceSampler(10, () => new ProcessUsage(cpu, 4 * GiB));
        cpu += 3.0; // three cores' worth over a one second window
        var sample = sampler.Sample(1.0);
        Assert.Equal(30.0, sample.CpuPercent, 9);
        Assert.Equal(4 * GiB, sample.FootprintBytes);

        cpu += 1.0; // the next window is measured from this reading, not from startup
        Assert.Equal(5.0, sampler.Sample(2.0).CpuPercent, 9);
    }

    [Fact]
    public void AnUnreadableProcessIsReportedAsUnknownNotZero()
    {
        var sampler = new OverlayResourceSampler(10, () => null);
        var sample = sampler.Sample(1.0);
        Assert.True(double.IsNaN(sample.CpuPercent));
        Assert.Null(sample.FootprintBytes);
        Assert.Contains("CPU ? · GPU N/A · RAM N/A", OverlayText.FormatTitle(new OverlayStats(0, 0, 0, sample, double.NaN, null, 0)));
    }

    [Fact]
    public void TheFirstReadingThatSucceedsHasNoBaseline()
    {
        var available = false;
        var cpu = 5.0;
        var sampler = new OverlayResourceSampler(10, () => available ? new ProcessUsage(cpu, 0) : null);
        Assert.True(double.IsNaN(sampler.Sample(1.0).CpuPercent));
        available = true;
        Assert.True(double.IsNaN(sampler.Sample(1.0).CpuPercent));
        cpu += 1.0;
        Assert.Equal(10.0, sampler.Sample(1.0).CpuPercent, 9);
    }

    [Theory]
    [InlineData(0UL, "0 MB")]
    [InlineData(640 * MiB, "640 MB")]
    [InlineData(GiB - 1, "1024 MB")]
    [InlineData(GiB, "1.0 GB")]
    [InlineData(6 * GiB + 100 * MiB, "6.1 GB")]
    public void BytesUseGigabytesFromOneGibibyte(ulong bytes, string expected)
    {
        Assert.Equal(expected, OverlayText.FormatBytes(bytes));
    }

    [Theory]
    [InlineData(0, "00:00:00")]
    [InlineData(59, "00:00:59")]
    [InlineData(397, "00:06:37")]
    [InlineData(3661, "01:01:01")]
    [InlineData(-5, "00:00:00")]
    public void ElapsedTimeIsHoursMinutesSeconds(long seconds, string expected)
    {
        Assert.Equal(expected, OverlayText.FormatElapsed(seconds));
    }

    [Fact]
    public void TitleShowsEveryFieldInOneFormat()
    {
        var resources = new ResourceSample(38.0, (ulong)(6.1 * GiB));
        var stats = new OverlayStats(26.8, 1920, 1080, resources, 71.2, (ulong)(4.8 * GiB), 397);
        Assert.Equal(
            "26.8 FPS (37.3 ms) · 1920×1080 · CPU 38% · GPU 71% · RAM 6.1 GB · VRAM 4.8 GB · 00:06:37",
            OverlayText.FormatTitle(stats));
    }

    [Fact]
    public void TitleOmitsWhatIsNotKnown()
    {
        var resources = new ResourceSample(3.0, 800 * MiB);
        var stats = new OverlayStats(0, 0, 0, resources, double.NaN, null, 0);
        Assert.Equal(
            "0.0 FPS · CPU 3% · GPU N/A · RAM 800 MB · 00:00:00",
            OverlayText.FormatTitle(stats));
    }

    [Fact]
    public void FormattingIgnoresTheCurrentCulture()
    {
        var previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("de-DE");
            var resources = new ResourceSample(38.0, 6 * GiB);
            var title = OverlayText.FormatTitle(new OverlayStats(26.8, 0, 0, resources, 50, null, 0));
            Assert.StartsWith("26.8 FPS (37.3 ms) · CPU 38%", title);
            Assert.Contains("RAM 6.0 GB", title);
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public void ProcessCanReadItsOwnUsage()
    {
        var usage = ProcessUsageReader.TryRead(Environment.ProcessId);
        Assert.NotNull(usage);
        Assert.True(usage.Value.CpuSeconds > 0);
        Assert.True(usage.Value.FootprintBytes > 0);
    }
}
