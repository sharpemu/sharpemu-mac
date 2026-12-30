// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The Deltas variation (SHARPEMU_DS_DRAW_BENCH_VARIATION=Deltas): draws that differ from the one before them in the user
/// data alone, recorded with SHARPEMU_DRAW_DELTA off (each an adjacent replay) and on in one run, rounds in ABBA order. The
/// resolvers are ahead of the worker, as in game, so what is measured is the worker's own time per draw.
/// </summary>
public sealed partial class DsDrawCostBenchTests
{
    private object MeasureDeltas(SceneRig rig, uint[] words, int draws, int warm, int rounds, ulong[] targets)
    {
        var saved = DrawDelta.Mode;
        try
        {
            return MeasureArms(rig, words, draws, warm, rounds, targets, nameof(Variation.Deltas),
            [
                ("Off", static () => DrawDelta.Mode = DrawDelta.DeltaMode.Off),
                ("On", static () => DrawDelta.Mode = DrawDelta.DeltaMode.On),
            ]);
        }
        finally
        {
            DrawDelta.Mode = saved;
        }
    }

    // One stream recorded with each arm's switches in one run, the arms in order and back (ABBA); every arm draws the same image.
    private object MeasureArms(SceneRig rig, uint[] words, int draws, int warm, int rounds, ulong[] targets, string variation,
        (string Name, Action Set)[] arms)
    {
        var address = rig.Memory.Upload<uint>(words, 256);
        var cpu = arms.Select(_ => new List<double>()).ToArray();
        var wall = arms.Select(_ => new List<double>()).ToArray();
        var instructions = arms.Select(_ => new List<double>()).ToArray();
        var cycles = arms.Select(_ => new List<double>()).ToArray();
        var allocated = new long[arms.Length];
        var checksums = new ulong[arms.Length];
        var counts = arms.Select(_ => new Dictionary<string, long>()).ToArray();
        ulong submission = 1_000_000;
        var coloured = 0L;
        ulong Checksum()
        {
            var checksum = 0xCBF29CE484222325UL;
            foreach (var target in targets)
            foreach (var word in MemoryMarshal.Cast<byte, uint>(rig.ReadImage(target, TargetSize, TargetSize, 16)))
            {
                checksum = (checksum ^ word) * 0x100000001B3UL;
                coloured += word != 0 ? 1 : 0;
            }

            return checksum;
        }

        warm = (warm + arms.Length - 1) / arms.Length * arms.Length;
        var measured = rounds * arms.Length;
        for (var round = 0; round < warm + measured; round++)
        {
            var place = round % (arms.Length * 2);
            var arm = place < arms.Length ? place : (arms.Length * 2) - 1 - place;
            arms[arm].Set();
            _ = DrawRepeat.TakeReport();
            _ = RenderRecorderStatistics.TakeInPlaceReport();
            rig.Host.CommandStream.EnqueueGraphics(address, (uint)words.Length, ++submission, null);
            // Time for the resolvers; spent awake, as the worker's core is at its clock in game.
            var ready = Stopwatch.GetTimestamp() + (Stopwatch.Frequency / 100);
            while (Stopwatch.GetTimestamp() < ready) Thread.SpinWait(20);
            var bytes = GC.GetAllocatedBytesForCurrentThread();
            var countsBefore = GameDispatchCostBenchTests.ThreadCounts();
            var cpuStarted = ThreadCpuNanoseconds();
            var started = Stopwatch.GetTimestamp();
            rig.RecordPending();
            var elapsed = Stopwatch.GetTimestamp() - started;
            var cpuElapsed = ThreadCpuNanoseconds() - cpuStarted;
            var countsAfter = GameDispatchCostBenchTests.ThreadCounts();
            bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
            rig.Drain();
            _ = rig.Host.ReadAndResetPerfCounters();
            if (round < warm) continue;
            wall[arm].Add(elapsed * 1e6 / Stopwatch.Frequency / draws);
            cpu[arm].Add(cpuElapsed / 1e3 / draws);
            instructions[arm].Add((countsAfter.Instructions - countsBefore.Instructions) / (double)draws);
            cycles[arm].Add((countsAfter.Cycles - countsBefore.Cycles) / (double)draws);
            allocated[arm] += bytes;
            foreach (Match match in Regex.Matches($"{DrawRepeat.TakeReport()} {RenderRecorderStatistics.TakeInPlaceReport()}", @"([a-z_]+)[=:](\d+)"))
                counts[arm][match.Groups[1].Value] = counts[arm].GetValueOrDefault(match.Groups[1].Value) + long.Parse(match.Groups[2].Value);
            if (round >= warm + measured - arms.Length) checksums[arm] = Checksum();
        }

        static double At(List<double> values, int quarter) => values.Order().ElementAt(values.Count * quarter / 4);
        for (var arm = 0; arm < arms.Length; arm++)
        {
            Output.WriteLine($"{variation}, {arms[arm].Name}: thread cpu median {At(cpu[arm], 2):F3} us/draw, p25 {At(cpu[arm], 1):F3}; wall median {At(wall[arm], 2):F3}, p25 {At(wall[arm], 1):F3}; " +
                $"instructions {At(instructions[arm], 2):F0}, cycles {At(cycles[arm], 2):F0}; " +
                $"{allocated[arm] / (double)(cpu[arm].Count * draws):F1} B/draw; {counts[arm]["repeated"]} repeats, {counts[arm]["deltas"]} deltas, {counts[arm]["draw_replays"]} replays (deltas included) " +
                $"of {counts[arm]["draws"]} draws; checksum {checksums[arm]:X16}; " +
                string.Join(" ", counts[arm].Where(pair => pair.Value != 0).Select(pair => $"{pair.Key}={pair.Value}")));
        }

        Output.WriteLine($"{coloured} target words are not 0");
        Assert.NotEqual(0, coloured);
        Assert.All(checksums, checksum => Assert.Equal(checksums[0], checksum));
        return new
        {
            variation,
            items = draws,
            rounds,
            arms = arms.Select((arm, index) => new
            {
                arm = arm.Name,
                cpuMedianMicroseconds = At(cpu[index], 2),
                cpuP25Microseconds = At(cpu[index], 1),
                wallMedianMicroseconds = At(wall[index], 2),
                wallP25Microseconds = At(wall[index], 1),
                instructionsMedian = At(instructions[index], 2),
                cyclesMedian = At(cycles[index], 2),
                allocatedBytesPerItem = allocated[index] / (double)(cpu[index].Count * draws),
                counters = counts[index],
            }).ToArray(),
            checksum = $"{checksums[0]:X16}",
        };
    }
}
