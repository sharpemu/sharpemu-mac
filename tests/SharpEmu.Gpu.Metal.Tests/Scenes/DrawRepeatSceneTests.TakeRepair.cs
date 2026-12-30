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

// SHARPEMU_TAKE_REPAIR on the device: a draw whose job is refused at the take, for real, draws what guest memory holds then.
public sealed partial class DrawRepeatSceneTests
{
    // A GPU write is recorded over the table the last draw's job read, after the job was resolved and before its draw takes it.
    // Without changes the write leaves the word as it was: refused as well, and the job's programs stand.
    [Theory]
    [InlineData(0, true)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    [InlineData(1, false)]
    [InlineData(2, false)]
    public void ATakeRefusedOverAWrittenTableDrawsWhatWasWritten(int mode, bool changes)
    {
        var saved = LiveSwitches.TakeRepair.Value;
        LiveSwitches.TakeRepair.SetNow(mode);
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
            _ = prefetch.TakeCounters();
            _ = prefetch.TakeRepairReport();

            // The first repeat holds the worker until the last draw's job is resolved, then records the write.
            var probes = 0;
            var ready = false;
            rig.Host.DrawRepeatProbe = () =>
            {
                if (++probes != 1) return;
                ready = SpinWait.SpinUntil(() => (long)resolved.GetValue(prefetch)! >= 2, TimeSpan.FromSeconds(20));
                rig.Host.FillGuestMemory(written, sizeof(uint), SceneState.F(changes ? 0.75f : 0.5f), allowHost: false);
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
            var report = prefetch.TakeRepairReport();
            var jobs = prefetch.TakeCounters();
            Output.WriteLine($"{jobs} probes={probes} {report}");
            Assert.True(ready, "the last draw's job was not resolved while the worker stood");
            Assert.Equal((2L, 0L, 1L, 1L), (jobs.Resolved, jobs.Abandoned, jobs.Taken, jobs.Refused));
            int Of(string name) => int.Parse(Regex.Match(report, $@"\b{name}=(\d+)").Groups[1].Value, CultureInfo.InvariantCulture);
            Assert.Equal((mode == 0 ? 0 : 1, mode == 0 || changes ? 0 : 1, mode == 2 ? 1 : 0, 0), (Of("repaired"), Of("unchanged"), Of("verified"), Of("verify_raced")));
            Assert.Matches(@"draw_takes_refused=\(ownership=\([a-z]+=1\)\)$", report);
            Assert.Equal([1f, 0.25f, 0f, 1f], mesh.Pixel(1, 8));
            Assert.Equal([changes ? 0.75f : 0.5f, 0.25f, 0f, 1f], mesh.Pixel(5, 8));
        }
        finally
        {
            LiveSwitches.TakeRepair.SetNow(saved);
        }
    }
}
