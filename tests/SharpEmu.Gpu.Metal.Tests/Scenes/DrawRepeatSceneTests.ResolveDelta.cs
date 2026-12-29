// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// SHARPEMU_RESOLVE_DELTA on the scenes of draw deltas: the programs each such draw's job makes from the job before it draw what
// those of its usual resolution do.
public sealed partial class DrawRepeatSceneTests
{
    [Theory]
    [InlineData(DeltaSource.Words)]
    [InlineData(DeltaSource.Buffer)]
    [InlineData(DeltaSource.Table)]
    public void DeltasResolvedFromTheJobBeforeThemRenderAsTheUsualResolution(DeltaSource source)
    {
        if (CreateRig() is not { } probe) return;
        // Without a command thread no draw job has a source to be a delta in.
        var threaded = probe.Host.UsesCommandThread;
        probe.Dispose();
        if (!threaded || ReplayOff) return;
        var saved = LiveSwitches.ResolveDelta.Value;
        byte[] Render(int mode, out string report)
        {
            LiveSwitches.ResolveDelta.SetNow(mode);
            _ = ResolveDelta.TakeReport();
            var image = RenderDeltas(source, DrawDelta.DeltaMode.On, out _);
            report = ResolveDelta.TakeReport();
            Output.WriteLine(report);
            return image;
        }

        try
        {
            _ = GpuFatal.TakeSpeculativeVerifyFailures();
            var off = Render(0, out var offReport);
            var on = Render(1, out var onReport);
            var verified = Render(2, out var verifyReport);
            Assert.Equal(off, on);
            Assert.Equal(off, verified);
            Assert.Contains("marked=0,taken=0,", offReport);
            int Of(string report, string name) => int.Parse(Regex.Match(report, $@"\b{name}=(\d+)").Groups[1].Value, CultureInfo.InvariantCulture);
            Assert.InRange(Of(onReport, "taken"), DeltaFrames, DeltaFrames * Stripes);
            Assert.InRange(Of(verifyReport, "verified"), DeltaFrames, DeltaFrames * Stripes);
            Assert.Equal(0, GpuFatal.TakeSpeculativeVerifyFailures());
        }
        finally
        {
            LiveSwitches.ResolveDelta.SetNow(saved);
        }
    }
}
