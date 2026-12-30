// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The TakeRepair variation (SHARPEMU_DS_DRAW_BENCH_VARIATION=TakeRepair): the draw stream with one draw in
/// SHARPEMU_DS_DRAW_BENCH_REFUSE_EVERY (31, about what Demon's Souls has, and no multiple of the stream's own periods) refused at its take as an owner of a range read
/// would refuse it, after the host's own check ran. Rounds without a refusal, with refusals and SHARPEMU_TAKE_REPAIR=0, and
/// with refusals repaired follow each other in A B C C B A order in one run, so what a refused take costs the worker is the
/// difference to the first. With everything the jobs read as they read it, and with the constants descriptor of every mesh's
/// table written between the resolution and the take; each with the stream as it is, whose draws the worker's resolution finds in
/// the resolve memo, and with a user data word of every draw written anew each round, as a title does that hands each draw its
/// own constants. The resolver is idle by then: no wait at the pipeline cache's gate
/// is in these times, though a game has it.
/// </summary>
public sealed partial class DsDrawCostBenchTests
{
    // The host of the prefetch, whose every nth answer for a draw's take is no.
    private sealed class RefusingEveryNth(IConcurrentResolveHost inner, int every) : IConcurrentResolveHost
    {
        internal bool Refuses;
        internal long Refused;
        // Before every nth answer, refused or not: what is written then is written after the draw's job was resolved.
        internal Action? BeforeNth;
        private int _asked;

        internal void StartRound() => _asked = 0;

        private bool Answer(bool stands)
        {
            if (++_asked % every != 0) return stands;
            BeforeNth?.Invoke();
            if (!Refuses) return stands;
            Refused++;
            return false;
        }

        public bool IsStillCurrent(object assumptions) => Answer(inner.IsStillCurrent(assumptions));
        public bool IsStillCurrentAcrossDispatches(object assumptions) => Answer(inner.IsStillCurrentAcrossDispatches(assumptions));
        public bool ResolvesConcurrently => inner.ResolvesConcurrently;
        public bool AllowsCallerResolution => inner.AllowsCallerResolution;
        public void BeginConcurrentResolve() => inner.BeginConcurrentResolve();
        public object EndConcurrentResolve() => inner.EndConcurrentResolve();
        public bool TryReadFinalDrawCounts(ulong address, Span<byte> record) => inner.TryReadFinalDrawCounts(address, record);
        public bool PrefetchesDispatches => inner.PrefetchesDispatches;
        public bool PrefetchedDispatchesCrossDispatches => inner.PrefetchedDispatchesCrossDispatches;
        public bool PrefetchedDrawsCrossDispatches => inner.PrefetchedDrawsCrossDispatches;
        public bool KernelFillWritesLogged => inner.KernelFillWritesLogged;
        public bool ImageClearWritesLogged => inner.ImageClearWritesLogged;
        public bool TakeVerifies(object assumptions) => inner.TakeVerifies(assumptions);
        public bool StillHoldsUncounted(object assumptions) => inner.StillHoldsUncounted(assumptions);
        public void NoteTakeRefused(ulong program) => inner.NoteTakeRefused(program);
        public void NoteDrawTakeRefused() => inner.NoteDrawTakeRefused();
        public void ReleaseAssumptions(object assumptions) => inner.ReleaseAssumptions(assumptions);
        public void PrepareBindingsAhead(in ShaderStageResources stage, bool dispatch) => inner.PrepareBindingsAhead(in stage, dispatch);
        public void ReleaseBindingsAhead(in ShaderStageResources stage) => inner.ReleaseBindingsAhead(in stage);
    }

    private static readonly FieldInfo PrefetchConcurrent =
        typeof(ParallelProgramPrefetch).GetField("_concurrent", BindingFlags.Instance | BindingFlags.NonPublic)!;

    private const int VerifyRounds = 6;

    // tables: where each mesh's table holds its constants descriptor, which is written between resolution and take.
    private object MeasureTakeRepair(SceneRig rig, uint[] words, int draws, int warm, int rounds, ulong[] targets,
        ulong[] tables)
    {
        var every = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_REFUSE_EVERY"), out var set) && set > 0 ? set : 31;
        var translation = (AgcExports.CommandStreamTranslation)TranslationField.GetValue(rig.Host)!;
        var prefetch = (ParallelProgramPrefetch)translation.Prefetch!;
        var inner = (IConcurrentResolveHost)PrefetchConcurrent.GetValue(prefetch)!;
        var refusing = new RefusingEveryNth(inner, every);
        var resolvedCount = typeof(ParallelProgramPrefetch).GetField("_resolvedCount", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var address = rig.Memory.Upload<uint>(words, 256);
        // The third word of the pixel stage's user data, which the programs do not read (SceneState writes a register a packet).
        var spare = Enumerable.Range(1, words.Length - 2)
            .Where(at => words[at] == Sh.UserDataPs0 + 2 && words[at - 1] == ScenePm4.Header(3, ScenePm4.OpSetShReg)).Select(at => at + 1).ToArray();
        Assert.True(spare.Length >= draws / 2, $"{spare.Length} of {draws}");
        var stamp = 0u;
        // Zeros, as the constants of every mesh are. Each write points at others than those before it did: a job may be resolved
        // many writes ahead, and must not find its own words again.
        const int ZeroBuffers = 4096;
        var zeros = rig.Memory.Upload<uint>(new uint[ZeroBuffers * 64], 256);
        var writes = 0;
        var saved = LiveSwitches.TakeRepair.Value;
        (string Name, bool Refuse, int Repair)[] arms = [("none refused", false, 1), ("refused, resolved anew", true, 0), ("refused, repaired", true, 1)];
        int[] order = [0, 1, 2, 2, 1, 0];
        ulong submission = 3_000_000;
        var results = new List<object>();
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

        static double At(List<double> values, int quarter) => values.Order().ElementAt(values.Count * quarter / 4);
        prefetch.WaitIdle();
        PrefetchConcurrent.SetValue(prefetch, refusing);
        try
        {
            foreach (var fresh in new[] { false, true })
            foreach (var moved in new[] { false, true })
            {
                // In every arm, so that all of them pay for the writes and the resolver has the same to do.
                refusing.BeforeNth = !moved ? null : () =>
                {
                    var descriptor = Descriptors.Buffer(zeros + ((ulong)(++writes % ZeroBuffers) * 256), 16, 2);
                    foreach (var table in tables) rig.Memory.Write<uint>(table, descriptor);
                };
                var cpu = arms.Select(_ => new List<double>()).ToArray();
                var instructions = arms.Select(_ => new List<double>()).ToArray();
                var allocated = new long[arms.Length];
                var checksums = new ulong[arms.Length];
                var refused = new long[arms.Length];
                var own = arms.Select(_ => new List<double>()).ToArray();
                var ahead = 0L;
                var verified = new Dictionary<string, int> { ["repaired"] = 0, ["unchanged"] = 0, ["verified"] = 0, ["verify_raced"] = 0, ["verify_replanned"] = 0 };
                var counts = arms.Select(_ => new Dictionary<string, double>()).ToArray();
                for (var round = 0; round < warm + (rounds * arms.Length) + VerifyRounds; round++)
                {
                    // The last rounds are repaired under verify, which stops the run at a repair that is not the draw's own resolution.
                    var verify = round >= warm + (rounds * arms.Length);
                    var arm = verify ? 2 : order[round % order.Length];
                    LiveSwitches.TakeRepair.SetNow(verify ? 2 : arms[arm].Repair);
                    refusing.Refuses = arms[arm].Refuse;
                    refusing.StartRound();
                    refusing.Refused = 0;
                    if (fresh)
                    {
                        foreach (var at in spare) rig.Memory.Write<uint>(address + ((ulong)at * sizeof(uint)), [++stamp]);
                    }

                    _ = prefetch.TakeRepairReport();
                    _ = RenderExecutor.TakeSynchronousResolveCounters();
                    var resolvedBefore = (long)resolvedCount.GetValue(prefetch)!;
                    rig.Host.CommandStream.EnqueueGraphics(address, (uint)words.Length, ++submission, null);
                    // Time for the resolver; spent awake, as the worker's core is at its clock in game.
                    var ready = Stopwatch.GetTimestamp() + (Stopwatch.Frequency / 100);
                    while (Stopwatch.GetTimestamp() < ready) Thread.SpinWait(20);
                    var resolvedAhead = (long)resolvedCount.GetValue(prefetch)! - resolvedBefore;
                    var bytes = GC.GetAllocatedBytesForCurrentThread();
                    var countsBefore = GameDispatchCostBenchTests.ThreadCounts();
                    var started = ThreadCpuNanoseconds();
                    rig.RecordPending();
                    var elapsed = ThreadCpuNanoseconds() - started;
                    var countsAfter = GameDispatchCostBenchTests.ThreadCounts();
                    bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
                    var (ownCount, ownMilliseconds) = RenderExecutor.TakeSynchronousResolveCounters();
                    rig.Drain();
                    _ = rig.Host.ReadAndResetPerfCounters();
                    if (round < warm) continue;
                    var report = prefetch.TakeRepairReport();
                    if (verify)
                    {
                        Assert.Empty(rig.Fatals);
                        foreach (var name in verified.Keys) verified[name] += int.Parse(Regex.Match(report, $@"\b{name}=(\d+)").Groups[1].Value, CultureInfo.InvariantCulture);
                        continue;
                    }

                    ahead += resolvedAhead;
                    if (arm == 1 && ownCount != 0) own[arm].Add(ownMilliseconds * 1000 / ownCount);
                    if (arm == 2) own[arm].Add(double.Parse(Regex.Match(report, @"\bms=([\d.]+)").Groups[1].Value, CultureInfo.InvariantCulture) * 1000 / refusing.Refused);
                    cpu[arm].Add(elapsed / 1e3);
                    instructions[arm].Add(countsAfter.Instructions - countsBefore.Instructions);
                    allocated[arm] += bytes;
                    refused[arm] += refusing.Refused;
                    foreach (Match match in Regex.Matches(report, @"([a-z_]+)=([\d.]+)"))
                        counts[arm][match.Groups[1].Value] = counts[arm].GetValueOrDefault(match.Groups[1].Value) + double.Parse(match.Groups[2].Value, CultureInfo.InvariantCulture);
                    if (round >= warm + (rounds * arms.Length) - arms.Length) checksums[arm] = Checksum();
                }

                var what = (fresh ? "fresh user data, " : "user data seen before, ") + (moved ? "tables written in between" : "nothing written in between");
                for (var arm = 0; arm < arms.Length; arm++)
                {
                    var perRound = refused[arm] / (double)rounds;
                    double PerRefusal(List<double>[] all, int quarter) => perRound == 0 ? 0 : (At(all[arm], quarter) - At(all[0], quarter)) / perRound;
                    Output.WriteLine($"TakeRepair, {what}, {arms[arm].Name}: thread cpu median {At(cpu[arm], 2) / draws:F3} us/draw, p25 {At(cpu[arm], 1) / draws:F3}; " +
                        $"{perRound:F1} of {draws} takes refused; per refused take: cpu median {PerRefusal(cpu, 2):F2} us, p25 {PerRefusal(cpu, 1):F2} us, " +
                        $"instructions {PerRefusal(instructions, 2):F0}, own clock {(own[arm].Count == 0 ? 0 : At(own[arm], 2)):F2} us (p25 {(own[arm].Count == 0 ? 0 : At(own[arm], 1)):F2}), {(perRound == 0 ? 0 : (allocated[arm] - allocated[0]) / (double)refused[arm]):F0} B; checksum {checksums[arm]:X16}; " +
                        string.Join(" ", counts[arm].Where(pair => pair.Value != 0).Select(pair => $"{pair.Key}={pair.Value.ToString("0.##", CultureInfo.InvariantCulture)}")));
                    results.Add(new
                    {
                        words = what, arm = arms[arm].Name, cpuMedianMicrosecondsPerDraw = At(cpu[arm], 2) / draws, refusedPerRound = perRound,
                        cpuMedianMicrosecondsPerRefusal = PerRefusal(cpu, 2), cpuP25MicrosecondsPerRefusal = PerRefusal(cpu, 1),
                        instructionsPerRefusal = PerRefusal(instructions, 2), ownClockMedianMicroseconds = own[arm].Count == 0 ? 0 : At(own[arm], 2), counters = counts[arm],
                    });
                }

                Output.WriteLine($"TakeRepair, {what}: {ahead / (double)(rounds * arms.Length):F0} of {draws} jobs resolved before the worker began; under verify " +
                    string.Join(" ", verified.Select(static pair => $"{pair.Key}={pair.Value}")));
                // A mesh's table is read by every draw's vertex stage: a repair that took the old words would have kept the programs.
                if (moved) Assert.Equal(0, counts[2]["unchanged"]);
                Assert.Equal(0, refused[0]);
                Assert.Equal(verified["repaired"], verified["verified"]);
                Assert.True(verified["verified"] > 0);
                Assert.True(refused[1] > 0 && refused[2] > 0);
                Assert.Equal(0, counts[1]["repaired"]);
                Assert.True(counts[2]["repaired"] > refused[2] * 0.9, $"{counts[2]["repaired"]} of {refused[2]}");
                Assert.NotEqual(0, coloured);
                Assert.All(checksums, checksum => Assert.Equal(checksums[0], checksum));
            }
        }
        finally
        {
            prefetch.WaitIdle();
            PrefetchConcurrent.SetValue(prefetch, inner);
            LiveSwitches.TakeRepair.SetNow(saved);
        }

        return new { variation = nameof(Variation.TakeRepair), items = draws, refuseEvery = every, rounds, arms = results };
    }
}
