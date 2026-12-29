// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The resolver's side of the Deltas variation: its time and allocation per job with SHARPEMU_RESOLVE_DELTA off and on in one
/// run, rounds in ABBA order. Once with the stream as it is, whose draws the resolve memo holds after the first round, and once
/// with a user data word of every draw written anew each round, as a title does that hands each draw its own constants (the
/// draws are then answered from their registers' shape). The times are sampled (SHARPEMU_MATERIALIZATION_TIMING_SAMPLE=1
/// times every job).
/// </summary>
public sealed partial class DsDrawCostBenchTests
{
    private object MeasureResolveDeltas(SceneRig rig, uint[] words, int warm, int rounds, ulong[] targets, (uint Low, uint High)[] materials)
    {
        var translation = (AgcExports.CommandStreamTranslation)typeof(MetalRenderHost)
            .GetField("_translation", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(rig.Host)!;
        var prefetch = translation.Prefetch!;
        var address = rig.Memory.Upload<uint>(words, 256);
        // The pixel stage's user data: the material pointer, then two words the program does not read.
        var spare = Enumerable.Range(0, words.Length - 3)
            .Where(at => words[at + 2] == 0 && words[at + 3] == 0 && materials.Contains((words[at], words[at + 1]))).Select(at => at + 2).ToArray();
        Assert.NotEmpty(spare);
        var saved = LiveSwitches.ResolveDelta.Value;
        ulong submission = 2_000_000;
        var stamp = 0u;
        var results = new List<object>();
        double Number(string report, string pattern) =>
            double.Parse(Regex.Match(report, pattern).Groups[1].Value, CultureInfo.InvariantCulture);
        ulong Checksum()
        {
            var checksum = 0xCBF29CE484222325UL;
            foreach (var target in targets)
            foreach (var word in MemoryMarshal.Cast<byte, uint>(rig.ReadImage(target, TargetSize, TargetSize, 16)))
                checksum = (checksum ^ word) * 0x100000001B3UL;
            return checksum;
        }

        try
        {
            foreach (var fresh in new[] { false, true })
            {
                var perJob = new[] { new List<double>(), new List<double>() };
                var bytes = new double[2];
                var measured = new int[2];
                var taken = new double[2];
                var jobs = new double[2];
                var checksums = new ulong[2];
                var paths = new string[2];
                for (var round = 0; round < warm + (rounds * 2); round++)
                {
                    var arm = (round % 4) is 0 or 3 ? 0 : 1;
                    LiveSwitches.ResolveDelta.SetNow(arm);
                    if (fresh)
                    {
                        foreach (var at in spare) rig.Memory.Write<uint>(address + ((ulong)at * sizeof(uint)), [++stamp]);
                    }

                    _ = prefetch.TakeResolverReport();
                    _ = prefetch.TakeResolveMilliseconds();
                    rig.Host.CommandStream.EnqueueGraphics(address, (uint)words.Length, ++submission, null);
                    // The resolvers get ahead of the worker, as in game.
                    var ready = Stopwatch.GetTimestamp() + (Stopwatch.Frequency / 100);
                    while (Stopwatch.GetTimestamp() < ready) Thread.SpinWait(20);
                    rig.RecordPending();
                    rig.Drain();
                    var report = prefetch.TakeResolverReport();
                    if (round < warm) continue;
                    var count = Number(report, @"shards=\(n=1,resolved=(\d+)");
                    perJob[arm].Add(prefetch.TakeResolveMilliseconds() * 1000 / count);
                    bytes[arm] += Number(report, @"alloc_b_per_job=(\d+)");
                    measured[arm]++;
                    jobs[arm] += count;
                    taken[arm] += Number(report, @"resolve_delta=\(.*?taken=(\d+)");
                    paths[arm] = Regex.Match(report, @"alloc_by_path=\([^)]*\)").Value + " " + Regex.Match(report, @"resolve_delta=\(.*?\)\)").Value;
                    if (round >= warm + (rounds * 2) - 2) checksums[arm] = Checksum();
                }

                var name = fresh ? "fresh words" : "words seen before";
                for (var arm = 0; arm < 2; arm++)
                {
                    var sorted = perJob[arm].Order().ToArray();
                    Output.WriteLine($"Resolver, {name}, resolve delta {(arm == 0 ? "off" : "on")}: median {sorted[sorted.Length / 2]:F3} us/job, " +
                        $"p25 {sorted[sorted.Length / 4]:F3}; {bytes[arm] / measured[arm]:F0} B/job (sampled); {taken[arm]} deltas of {jobs[arm]} jobs; " +
                        $"checksum {checksums[arm]:X16}; last round {paths[arm]}");
                    results.Add(new
                    {
                        words = name, resolveDelta = arm, medianMicrosecondsPerJob = sorted[sorted.Length / 2], bytesPerJob = bytes[arm] / measured[arm],
                        deltas = taken[arm], jobs = jobs[arm],
                    });
                }

                Assert.Equal(0, taken[0]);
                Assert.True(taken[1] > jobs[1] / 2, $"{taken[1]} of {jobs[1]}");
                Assert.Equal(checksums[0], checksums[1]);
            }
        }
        finally
        {
            LiveSwitches.ResolveDelta.SetNow(saved);
        }

        return new { variation = "ResolveDeltas", arms = results };
    }
}
