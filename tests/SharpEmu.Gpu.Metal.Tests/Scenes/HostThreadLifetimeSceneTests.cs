// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A disposed render host ends every thread it started. The scene tests make a host per rig, hundreds a run, and a
/// host disposed without the presenter's shutdown left its command thread and the translation's program resolvers
/// parked for good: some two thousand threads by the end of the device run, waking on timed waits, the run three
/// times slower and its timing-sensitive tests failing.
/// </summary>
public sealed class HostThreadLifetimeSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 16;
    private const int Hosts = 6;

    [Fact]
    public void ADisposedHostLeavesNoThreadOfItsOwnRunning()
    {
        // The first host starts what the process keeps (the shared library compile pool, the archive writer):
        // the baseline is taken after it, and every host after it must leave the counts where they were.
        if (!RunOneHost(out _))
        {
            return;
        }

        var baseline = SettledSnapshot(null);
        for (var index = 0; index < Hosts; index++)
        {
            Assert.True(RunOneHost(out var whileRunning));
            // The host really started the threads this test is about.
            Assert.True(whileRunning[DeferredCommandThread.ThreadName] >= 1, Describe("while running", whileRunning));
            Assert.True(whileRunning[ParallelProgramPrefetch.ThreadName] >= 1, Describe("while running", whileRunning));
        }

        var after = SettledSnapshot(baseline);
        Output.WriteLine(Describe("baseline", baseline));
        Output.WriteLine(Describe("after", after));
        foreach (var (kind, count) in after)
        {
            Assert.True(count <= baseline.GetValueOrDefault(kind),
                $"{Hosts} disposed hosts left {count - baseline.GetValueOrDefault(kind)} \"{kind}\" thread(s) running. {Describe("after", after)}");
        }

        Assert.Equal(baseline.GetValueOrDefault(DeferredCommandThread.ThreadName), after.GetValueOrDefault(DeferredCommandThread.ThreadName));
        Assert.Equal(baseline.GetValueOrDefault(ParallelProgramPrefetch.ThreadName), after.GetValueOrDefault(ParallelProgramPrefetch.ThreadName));
        Assert.Equal(baseline.GetValueOrDefault(GuestFramePacer.ThreadName), after.GetValueOrDefault(GuestFramePacer.ThreadName));
    }

    // One rig through one draw (the command thread, the frame pacer and the resolvers start), then disposed as the
    // scene tests dispose it.
    private bool RunOneHost(out IReadOnlyDictionary<string, int> whileRunning)
    {
        whileRunning = new Dictionary<string, int>();
        using var rig = CreateRig();
        if (rig is null)
        {
            return false;
        }

        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        rig.Submit(rig.DrawMesh(new ScenePm4(), state,
        [
            SceneVertex.At(-1, -1, 0.5f, 1, 0, 0),
            SceneVertex.At(1, -1, 0.5f, 1, 0, 0),
            SceneVertex.At(-1, 1, 0.5f, 1, 0, 0),
        ]));
        Assert.Equal(0xFF0000FFu, SceneDraws.Pixel(rig.ReadImage(target, Size, Size), Size, 1, Size - 2));
        var counts = new Dictionary<string, int>(HostThreadLifetime.Snapshot(), StringComparer.Ordinal);
        counts.TryAdd(DeferredCommandThread.ThreadName, 0);
        counts.TryAdd(ParallelProgramPrefetch.ThreadName, 0);
        whileRunning = counts;
        return true;
    }

    // The counts once no kind has fallen for a while: a thread may still be leaving when Dispose returns (one that
    // was reported and left). With a target, waits (bounded) until no kind is above it.
    private static IReadOnlyDictionary<string, int> SettledSnapshot(IReadOnlyDictionary<string, int>? target)
    {
        var deadline = Stopwatch.GetTimestamp() + 10 * Stopwatch.Frequency;
        var snapshot = HostThreadLifetime.Snapshot();
        while (Stopwatch.GetTimestamp() < deadline)
        {
            Thread.Sleep(50);
            var next = HostThreadLifetime.Snapshot();
            var settled = next.All(pair => pair.Value == snapshot.GetValueOrDefault(pair.Key)) &&
                (target is null || next.All(pair => pair.Value <= target.GetValueOrDefault(pair.Key)));
            snapshot = next;
            if (settled)
            {
                break;
            }
        }

        return snapshot;
    }

    private static string Describe(string label, IReadOnlyDictionary<string, int> counts) =>
        $"{label}: " + string.Join(", ", counts.OrderBy(pair => pair.Key, StringComparer.Ordinal).Select(pair => $"\"{pair.Key}\"={pair.Value}"));
}
