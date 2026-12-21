// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The render host as the guest stall watchdog sees it, while its stream waits for a label nobody writes: the report
/// names the wait, and what the host does meanwhile (the retries, the commits before each wait) is no progress.
/// </summary>
public sealed class StallReportSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint OpWaitRegisterMemory = 0x3C;
    private const uint EqualInMemory = 0x13;

    [Fact]
    public void AStreamThatWaitsForEverIsReportedAndIsNoProgress()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var label = rig.Memory.Upload<uint>([0], 256);
        var before = GuestGpuProgress.Shared.SampleLocal().LastWork;
        rig.Enqueue(new ScenePm4()
            .Packet(ScenePm4.OpNumInstances, 1)
            .Packet(OpWaitRegisterMemory, EqualInMemory, (uint)label, (uint)(label >> 32), 1, 0xFFFF_FFFF, 0)
            .ToArray());
        Run(rig, TimeSpan.FromSeconds(20), () => Report(rig).Contains($"blocked=True,wait=GuestMemory@0x{label:X}", StringComparison.Ordinal));
        var report = Report(rig);
        output.WriteLine(report);
        Assert.Contains($"blocked=True,wait=GuestMemory@0x{label:X}", report);
        Assert.Contains("worker: stream=[", report);
        Assert.Contains("compiles: ", report);

        // The packets before the wait counted; many retry intervals of waiting do not.
        Run(rig, TimeSpan.FromMilliseconds(300), static () => false);
        var blocked = GuestGpuProgress.Shared.SampleLocal();
        Assert.NotEqual(before, blocked.LastWork);
        Run(rig, TimeSpan.FromSeconds(1.5), static () => false);
        var later = GuestGpuProgress.Shared.SampleLocal();
        Assert.Equal(blocked with { SampledAt = later.SampledAt }, later);

        rig.Memory.Write32(label, 1);
        rig.Host.CommandStream.RetryBlocked();
        rig.Drain();
        Assert.NotEqual(blocked.LastWork, GuestGpuProgress.Shared.SampleLocal().LastWork);
        Assert.Empty(rig.Fatals);
    }

    // The stream's own waits for the worker hold guest sleeps as a compile does, but they are none: whether the worker gets
    // anywhere is for its work to say. The test thread is the worker and does nothing until it is asked to.
    [Fact]
    public void AStreamThatWaitsForTheWorkerIsNoCompile()
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        using var rig = CreateRig();
        if (rig is null) return;
        Assert.True(rig.Host.UsesCommandThread);
        rig.Drain();
        var stream = (DeferredCommandThread)typeof(MetalRenderHost).GetField("_commandThread", flags)!.GetValue(rig.Host)!;
        var runTagged = typeof(MetalRenderHost).GetMethod("RunTagged", flags)!;

        void StreamWaits(string state, Action onStream)
        {
            Assert.True(rig.Host.CommandStream.TryEnqueueControlBarrier(onStream, static () => { }));
            Assert.True(SpinWait.SpinUntil(() => stream.DescribeState().Contains(state, StringComparison.Ordinal), TimeSpan.FromSeconds(20)),
                stream.DescribeState());
            // The state is set just before the wait begins, so once would not do.
            for (var look = 0; look < 25; look++)
            {
                Assert.Equal(0, GuestGpuProgress.Shared.SampleLocal().Compiles);
                Thread.Sleep(2);
            }

            rig.Drain();
        }

        StreamWaits("stream=[waiting for a call to the worker]", () => runTagged.Invoke(rig.Host, [(Action)(static () => { }), "test", 0]));
        StreamWaits("stream=[waiting for queue room]", () =>
        {
            // More than the deepest queue SHARPEMU_DEFERRED_QUEUE_DEPTH gives.
            for (var item = 0; item < 5000; item++) stream.Post(static () => { });
        });
        Assert.Empty(rig.Fatals);
    }

    [Fact]
    public void ASlowCompileIsNamedWithItsShaderAndTime() =>
        Assert.Equal("[METAL-V2][COMPILE-SLOW] a compute pipeline the game asked for took 12.5 s: hash=0x00000000000000AB",
            MetalRenderHost.FormatSlowCompile("compute pipeline", 0xAB, TimeSpan.FromSeconds(12.46)));

    private static string Report(SceneRig rig) => string.Join('\n', rig.Host.DescribeStall());

    // The worker's loop, park included, until the condition or the time is over.
    private static void Run(SceneRig rig, TimeSpan time, Func<bool> until)
    {
        var clock = Stopwatch.StartNew();
        while (clock.Elapsed < time && !until())
        {
            rig.Step();
            Thread.Sleep(2);
        }
    }
}
