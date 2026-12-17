// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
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

    // A rig disposed with draws the command thread has handed over and the worker has not run (a scene that ends
    // without draining): Dispose runs them as the presenter's shutdown does, while the host still records, and its
    // threads still end. Run before the host counted as disposed, they failed ("An automatic draw has no recording
    // command buffer"), and the stop gave up with the command thread and the resolvers still running.
    [Fact]
    public void AHostDisposedWithItsStreamMidwayStillEndsItsThreads()
    {
        if (!RunOneHost(out _))
        {
            return;
        }

        var baseline = SettledSnapshot(null);
        for (var index = 0; index < Hosts; index++)
        {
            var rig = CreateRig()!;
            var target = rig.ColorTarget(Size, Size);
            var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            for (var draw = 0; draw < 4; draw++)
            {
                rig.Enqueue(rig.DrawMesh(new ScenePm4(), state, SceneDraws.Quad(0.5f, 0, 1, 0)).ToArray());
            }

            // The command thread starts and takes the stream; nothing waits for what it hands over.
            rig.Step();
            Assert.Empty(DisposeCapturingErrors(rig).Where(line => line.Contains("[WARN]", StringComparison.Ordinal)));
        }

        var after = SettledSnapshot(baseline);
        Output.WriteLine(Describe("baseline", baseline));
        Output.WriteLine(Describe("after", after));
        Assert.Equal(baseline.GetValueOrDefault(DeferredCommandThread.ThreadName), after.GetValueOrDefault(DeferredCommandThread.ThreadName));
        Assert.Equal(baseline.GetValueOrDefault(ParallelProgramPrefetch.ThreadName), after.GetValueOrDefault(ParallelProgramPrefetch.ThreadName));
        Assert.Equal(baseline.GetValueOrDefault(GuestFramePacer.ThreadName), after.GetValueOrDefault(GuestFramePacer.ThreadName));
    }

    // Dispose joins the threads it ends, not merely tells them to end: right after it has stopped them, and again the
    // moment it returns, with no settling, the counts are back where they were. (A settled count passed with the
    // resolvers' join removed: they leave within microseconds of the wake, long before a settle.)
    [Fact]
    public void TheCountsAreBackTheMomentDisposeHasStoppedTheThreads()
    {
        if (!RunOneHost(out _))
        {
            return;
        }

        var baseline = SettledSnapshot(null);
        string[] kinds = [DeferredCommandThread.ThreadName, ParallelProgramPrefetch.ThreadName, GuestFramePacer.ThreadName];
        for (var index = 0; index < Hosts; index++)
        {
            IReadOnlyDictionary<string, int>? atStop = null;
            IReadOnlyDictionary<string, int>? atReturn = null;
            Assert.True(RunOneHost(out var whileRunning, host => host.ThreadsStoppedForTests = () => atStop = HostThreadLifetime.Snapshot(),
                () => atReturn = HostThreadLifetime.Snapshot()));
            Assert.True(whileRunning[ParallelProgramPrefetch.ThreadName] > baseline.GetValueOrDefault(ParallelProgramPrefetch.ThreadName),
                Describe("while running", whileRunning));
            Assert.NotNull(atStop);
            Assert.NotNull(atReturn);
            foreach (var kind in kinds)
            {
                Assert.True(baseline.GetValueOrDefault(kind) == atStop.GetValueOrDefault(kind),
                    $"\"{kind}\" right after Dispose stopped the threads: {atStop.GetValueOrDefault(kind)}, baseline {baseline.GetValueOrDefault(kind)}. {Describe("at stop", atStop)}");
                Assert.True(baseline.GetValueOrDefault(kind) == atReturn.GetValueOrDefault(kind),
                    $"\"{kind}\" the moment Dispose returned: {atReturn.GetValueOrDefault(kind)}, baseline {baseline.GetValueOrDefault(kind)}. {Describe("at return", atReturn)}");
            }
        }
    }

    // A thread still running when its owner's bounded join gives up (here the completion queue's, held in a piece of
    // completion work the test blocks) is reported and left, and Dispose does not release what it may still read: the
    // shared event (which the queue does not retain) and the host state completion work touches. Once let go, the
    // work reads the host's completed serial through the shared event and the thread ends, with no crash. Dispose
    // released the event and the rest under it before.
    [Fact]
    public void AThreadLeftRunningAtDisposeKeepsWhatItStillReads()
    {
        if (!RunOneHost(out _))
        {
            return;
        }

        var baseline = SettledSnapshot(null).GetValueOrDefault(MetalCompletionQueue.ThreadName);
        var rig = CreateRig()!;
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        // Never hang the run: the work is let go after a while whatever happens.
        using var safety = new Timer(_ => release.Set(), null, TimeSpan.FromSeconds(60), Timeout.InfiniteTimeSpan);
        var host = rig.Host;
        ulong? readAfterDispose = null;
        Exception? failure = null;
        host.Completions.Enqueue(0, () =>
        {
            entered.Set();
            release.Wait();
            try
            {
                readAfterDispose = host.ReadCompletedSerial(useCompletedSnapshot: false);
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        });
        Assert.True(entered.Wait(TimeSpan.FromSeconds(10)), "The completion work never ran");

        var errors = DisposeCapturingErrors(rig);

        Assert.False(release.IsSet, "Dispose took as long as the safety timer");
        Assert.Contains(errors, line => line.Contains($"\"{MetalCompletionQueue.ThreadName}\" did not end", StringComparison.Ordinal));
        Assert.Single(errors, line => line.Contains("[METAL-V2][WARN] The render host left threads running", StringComparison.Ordinal));
        Assert.Contains(host.KeptOnDispose, kept => kept.Contains("shared event", StringComparison.Ordinal));
        Assert.Contains(host.KeptOnDispose, kept => kept.Contains("guest memory", StringComparison.Ordinal));

        release.Set();
        Assert.True(SpinWait.SpinUntil(() => HostThreadLifetime.Live(MetalCompletionQueue.ThreadName) <= baseline, TimeSpan.FromSeconds(10)),
            "The completion thread did not end once its work was let go");
        Assert.Null(failure);
        Assert.NotNull(readAfterDispose);
    }

    // A host whose command thread was stopped before it ever started (the presenter's shutdown, or Dispose) starts none
    // afterwards: the worker step refuses. It started a command thread (and a frame pacer) that nobody would stop.
    [Fact]
    public void AHostStoppedBeforeItsCommandThreadStartedStartsNoneAfter()
    {
        if (!RunOneHost(out _))
        {
            return;
        }

        var baseline = SettledSnapshot(null).GetValueOrDefault(DeferredCommandThread.ThreadName);
        var rig = CreateRig()!;
        try
        {
            Assert.True(rig.Host.StopCommandThread());
            var target = rig.ColorTarget(Size, Size);
            var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            rig.Enqueue(rig.DrawMesh(new ScenePm4(), state, SceneDraws.Quad(0.5f, 0, 1, 0)).ToArray());

            Assert.Throws<ObjectDisposedException>(rig.Step);
            Assert.Equal(baseline, HostThreadLifetime.Live(DeferredCommandThread.ThreadName));
        }
        finally
        {
            rig.Dispose();
        }
    }

    // Disposes the rig with the host's standard error captured (the scene tests run one at a time).
    private static string[] DisposeCapturingErrors(SceneRig rig)
    {
        var saved = Console.Error;
        using var captured = new StringWriter();
        Console.SetError(captured);
        try
        {
            rig.Dispose();
        }
        finally
        {
            Console.SetError(saved);
        }

        var lines = captured.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries);
        foreach (var line in lines)
        {
            saved.WriteLine(line);
        }

        return lines;
    }

    // One rig through one draw (the command thread, the frame pacer and the resolvers start), then disposed as the
    // scene tests dispose it.
    // With prepare, it is given the host after the draw, before Dispose; afterDispose runs the moment Dispose returns.
    private bool RunOneHost(out IReadOnlyDictionary<string, int> whileRunning, Action<MetalRenderHost>? prepare = null,
        Action? afterDispose = null)
    {
        whileRunning = new Dictionary<string, int>();
        var rig = CreateRig();
        if (rig is null)
        {
            return false;
        }

        try
        {
            RunOneDraw(rig, out whileRunning);
            prepare?.Invoke(rig.Host);
        }
        finally
        {
            rig.Dispose();
            afterDispose?.Invoke();
        }

        return true;
    }

    private static void RunOneDraw(SceneRig rig, out IReadOnlyDictionary<string, int> whileRunning)
    {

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
