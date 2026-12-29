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
        var address = rig.Memory.Upload<uint>(words, 256);
        var saved = DrawDelta.Mode;
        DrawDelta.DeltaMode[] arms = [DrawDelta.DeltaMode.Off, DrawDelta.DeltaMode.On];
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

        try
        {
            for (var round = 0; round < warm + (rounds * 2); round++)
            {
                var arm = (round % 4) is 0 or 3 ? 0 : 1;
                DrawDelta.Mode = arms[arm];
                _ = DrawRepeat.TakeReport();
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
                foreach (Match match in Regex.Matches(DrawRepeat.TakeReport(), @"([a-z_]+)=(\d+)"))
                    counts[arm][match.Groups[1].Value] = counts[arm].GetValueOrDefault(match.Groups[1].Value) + long.Parse(match.Groups[2].Value);
                if (round >= warm + (rounds * 2) - 2) checksums[arm] = Checksum();
            }
        }
        finally
        {
            DrawDelta.Mode = saved;
        }

        static double At(List<double> values, int quarter) => values.Order().ElementAt(values.Count * quarter / 4);
        for (var arm = 0; arm < arms.Length; arm++)
        {
            Output.WriteLine($"Deltas, delta {arms[arm]}: thread cpu median {At(cpu[arm], 2):F3} us/draw, p25 {At(cpu[arm], 1):F3}; wall median {At(wall[arm], 2):F3}, p25 {At(wall[arm], 1):F3}; " +
                $"instructions {At(instructions[arm], 2):F0}, cycles {At(cycles[arm], 2):F0}; " +
                $"{allocated[arm] / (double)(cpu[arm].Count * draws):F1} B/draw; {counts[arm]["deltas"]} deltas of {counts[arm]["draws"]} draws; checksum {checksums[arm]:X16}; " +
                string.Join(" ", counts[arm].Where(pair => pair.Value != 0).Select(pair => $"{pair.Key}={pair.Value}")));
        }

        Output.WriteLine(RenderRecorderStatistics.TakeInPlaceReport());
        Output.WriteLine($"{coloured} target words are not 0");
        Assert.NotEqual(0, coloured);
        Assert.Equal(checksums[0], checksums[1]);
        return new
        {
            variation = nameof(Variation.Deltas),
            items = draws,
            rounds,
            arms = arms.Select((mode, arm) => new
            {
                delta = mode.ToString(),
                cpuMedianMicroseconds = At(cpu[arm], 2),
                cpuP25Microseconds = At(cpu[arm], 1),
                wallMedianMicroseconds = At(wall[arm], 2),
                wallP25Microseconds = At(wall[arm], 1),
                instructionsMedian = At(instructions[arm], 2),
                cyclesMedian = At(cycles[arm], 2),
                allocatedBytesPerItem = allocated[arm] / (double)(cpu[arm].Count * draws),
                counters = counts[arm],
            }).ToArray(),
            checksum = $"{checksums[0]:X16}",
        };
    }
}
