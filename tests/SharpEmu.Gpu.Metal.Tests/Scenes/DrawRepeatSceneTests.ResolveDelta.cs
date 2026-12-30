// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Reflection;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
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

    // The stream writes the pixel program's code between a draw and one that differs in its user data alone. No item of the write
    // holds the second draw's job, so the job may be resolved long before or after the write runs: either way the draw has the
    // code as written. The repeats keep the worker behind the command thread.
    [Theory]
    [InlineData(0, 4000)]
    [InlineData(1, 4000)]
    [InlineData(2, 4000)]
    [InlineData(1, 0)]
    public void ADeltaBehindAWriteToItsPixelCodeIsDrawnWithTheCodeAsWritten(int mode, int repeats)
    {
        var saved = LiveSwitches.ResolveDelta.Value;
        LiveSwitches.ResolveDelta.SetNow(mode);
        try
        {
            using var modes = new DeltaModes(DrawDelta.DeltaMode.On);
            if (CreateRig() is not { } created) return;
            using var rig = created;
            if (!rig.Host.UsesCommandThread) return;
            var mesh = new StripeMesh(rig);
            // The export's register word: the write turns v2, v3, v4, v5 into v3, v2, v4, v5, which swaps red and green.
            var code = (uint[])ConstantColor.Clone();
            var address = rig.Program(code) + (5 * sizeof(uint));
            var warm = new ScenePm4();
            mesh.Programs(warm, code, Colour(1, 0, 0));
            mesh.Stripe(warm, 0);
            rig.Submit(warm);
            _ = ResolveDelta.TakeReport();
            _ = GpuFatal.TakeSpeculativeVerifyFailures();

            var pm4 = new ScenePm4();
            mesh.Programs(pm4, code, Colour(1, 0, 0));
            mesh.Stripe(pm4, 0);
            pm4.Packet(ScenePm4.OpWriteData, 1u << 8, (uint)address, (uint)(address >> 32), 0x05040203u);
            // Shader instruction caches among the invalidated ones.
            pm4.Packet(ScenePm4.OpAcquireMemory, 0, 0xFFFFFFFF, 0xFF, 0, 0, 10, (1u << 15) | (1u << 14) | (1u << 9) | (1u << 8) | (1u << 7) | 1u);
            for (var index = 0; index < repeats; index++)
            {
                mesh.Triangle(pm4, 1, index & 1);
            }

            pm4.Shader(Sh.UserDataPs0, Colour(0.5f, 0, 0));
            mesh.Stripe(pm4, 2);
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            var report = ResolveDelta.TakeReport();
            Output.WriteLine(report);
            Assert.Equal([0f, 0.5f, 0f, 1f], mesh.Pixel(5, 8));
            Assert.Contains(mode == 0 ? "marked=0," : "marked=1,", report);
            Assert.Equal(0, GpuFatal.TakeSpeculativeVerifyFailures());
        }
        finally
        {
            LiveSwitches.ResolveDelta.SetNow(saved);
        }
    }

    // A GPU write is recorded over the table a delta's job read, after the job was resolved and before its draw takes it: the take
    // refuses the job over what it assumed of its reads, and the draw is resolved again behind the write.
    [Fact]
    public void ADeltaWhoseTableIsWrittenAfterItWasResolvedIsResolvedAgain()
    {
        var saved = LiveSwitches.ResolveDelta.Value;
        LiveSwitches.ResolveDelta.SetNow(1);
        try
        {
            using var modes = new DeltaModes(DrawDelta.DeltaMode.On);
            if (CreateRig() is not { } created) return;
            using var rig = created;
            if (!rig.Host.UsesCommandThread || ReplayOff) return;
            var translation = (AgcExports.CommandStreamTranslation)typeof(MetalRenderHost)
                .GetField("_translation", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(rig.Host)!;
            if (translation.Prefetch is not { } prefetch) return;
            var resolved = typeof(ParallelProgramPrefetch).GetField("_resolvedCount", BindingFlags.Instance | BindingFlags.NonPublic)!;
            var mesh = new StripeMesh(rig);
            uint[] Table(float red, out ulong address)
            {
                address = rig.Memory.Upload<float>([red, 0.25f, 0, 1]);
                return [0, 0, 0, 0, Descriptors.Lo(address), Descriptors.Hi(address)];
            }

            var first = Table(1, out _);
            var second = Table(0.5f, out var written);
            var warm = new ScenePm4();
            mesh.Programs(warm, TableColour, first);
            mesh.Stripe(warm, 0);
            rig.Submit(warm);
            _ = ResolveDelta.TakeReport();
            _ = prefetch.TakeCounters();

            // The first repeat holds the worker until the delta's job is resolved, then records the write.
            var probes = 0;
            var ready = false;
            rig.Host.DrawRepeatProbe = () =>
            {
                if (++probes != 1) return;
                ready = SpinWait.SpinUntil(() => (long)resolved.GetValue(prefetch)! >= 2, TimeSpan.FromSeconds(20));
                rig.Host.FillGuestMemory(written, sizeof(uint), SceneState.F(0.75f), allowHost: false);
            };
            var pm4 = new ScenePm4();
            mesh.Programs(pm4, TableColour, first);
            mesh.Stripe(pm4, 0);
            mesh.Triangle(pm4, 1, 0);
            mesh.Triangle(pm4, 1, 1);
            pm4.Shader(Sh.UserDataPs0, second);
            mesh.Stripe(pm4, 2);
            rig.Submit(pm4);
            rig.Host.DrawRepeatProbe = null;
            Assert.Empty(rig.Fatals);
            var report = ResolveDelta.TakeReport();
            var jobs = prefetch.TakeCounters();
            Output.WriteLine($"{jobs} probes={probes} {report}");
            Assert.True(ready, "the delta's job was not resolved while the worker stood");
            Assert.Contains("marked=1,taken=1,", report);
            Assert.Equal((2L, 0L, 1L, 1L), (jobs.Resolved, jobs.Abandoned, jobs.Taken, jobs.Refused));
            Assert.Equal([1f, 0.25f, 0f, 1f], mesh.Pixel(1, 8));
            Assert.Equal([0.75f, 0.25f, 0f, 1f], mesh.Pixel(5, 8));
        }
        finally
        {
            LiveSwitches.ResolveDelta.SetNow(saved);
        }
    }
}
