// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// The stop (the presenter cancelling the worker's waits) cutting short a wait that native occlusion stands on. The GPU is
// held on a shared event the test signals, so nothing the stop does can race with the GPU finishing.
public sealed partial class NativeOcclusionSceneTests
{
    private static readonly nint SelNewSharedEvent = MetalNative.Selector("newSharedEvent");
    private static readonly nint SelSetSignaledValue = MetalNative.Selector("setSignaledValue:");
    private static readonly nint SelEncodeWaitForEvent = MetalNative.Selector("encodeWaitForEvent:value:");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private const int HeldGpuMilliseconds = 30_000;

    // The counter bank holds the count the GPU has resolved so far. A read of it whose wait the stop cut short used to
    // answer with that partial count as if the GPU had finished (and an interpreter that asks writes it as a ZPASS
    // result); it is refused now, as every read whose wait the stop cut short is (UnlandedReadException, counted). A
    // resumed wait is real again: the read waits for the GPU and answers the whole count.
    [Fact]
    public void ACounterReadWhoseWaitTheStopCutShortIsRefusedNotAnsweredWithAPartialCount()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.NativeOcclusionEnabled = true;
        var target = rig.ColorTarget(Size, Size);
        var gate = HoldGpu(host, out var watchdog);
        var refusedBefore = host.UnlandedReadsRefused;
        try
        {
            var pm4 = new ScenePm4();
            var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            state.Context[Cx.DbCountControl] = 1u << 8;
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
            rig.Enqueue(pm4.ToArray());
            rig.RecordPending();

            host.Completions.CancelWaits();
            try
            {
                var refused = Assert.Throws<UnlandedReadException>(() => host.TryReadOcclusionCounter(0, out _));
                Output.WriteLine(refused.Message);
            }
            finally
            {
                host.Completions.ResumeWaits();
            }

            Assert.Equal(refusedBefore + 1, host.UnlandedReadsRefused);
            MetalNative.SendVoid(gate, SelSetSignaledValue, (nint)1);
            Assert.True(host.TryReadOcclusionCounter(0, out var count));
            Assert.Equal((ulong)Size * Size, count);
        }
        finally
        {
            MetalNative.SendVoid(gate, SelSetSignaledValue, (nint)1);
            watchdog.Dispose();
        }

        rig.Drain();
        MetalNative.SendVoid(gate, SelRelease);
        Assert.Equal(refusedBefore + 1, host.UnlandedReadsRefused);
        Assert.Empty(rig.Fatals);
    }

    // Every batch of the budget is still unretired when a pass opens, and the stop cuts the wait for the oldest short.
    // MakeRoom used to return with nothing retired, and the pass then failed as a broken invariant ("did not retire a
    // batch", fatal: the process ends at a stop). The pass is refused now like a read the stop cut short: counted, the
    // slice ends, nothing fatal.
    [Fact]
    public void APassOpeningWhenTheStopCutsTheBatchBudgetWaitShortIsRefusedNotFatal()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.NativeOcclusionEnabled = true;
        host.NativeOcclusionBatchBudget = 2;
        var targets = new[] { rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size) };
        var gate = HoldGpu(host, out var watchdog);
        var refusedBefore = host.UnlandedReadsRefused;
        Exception? failure = null;
        try
        {
            var pm4 = new ScenePm4();
            for (var i = 0; i < 2; i++) CountedDraw(rig, pm4, targets[i]);
            rig.Enqueue(pm4.ToArray());
            rig.RecordPending();
            Assert.Equal(2, host.NativeOcclusionTotals.Buffers);

            host.Completions.CancelWaits();
            try
            {
                var third = new ScenePm4();
                CountedDraw(rig, third, targets[2]);
                failure = Record.Exception(() =>
                {
                    rig.Enqueue(third.ToArray());
                    rig.RecordPending();
                });
            }
            finally
            {
                host.Completions.ResumeWaits();
            }
        }
        finally
        {
            MetalNative.SendVoid(gate, SelSetSignaledValue, (nint)1);
            watchdog.Dispose();
        }

        Output.WriteLine($"failure={failure?.GetType().Name}: {failure?.Message} refused={host.UnlandedReadsRefused - refusedBefore}");
        Assert.Empty(rig.Fatals);
        Assert.Equal(refusedBefore + 1, host.UnlandedReadsRefused);
        Assert.NotNull(failure);
        host.FlushAndWaitForGpu();
        MetalNative.SendVoid(gate, SelRelease);
    }

    private static void CountedDraw(SceneRig rig, ScenePm4 pm4, ulong target)
    {
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
    }

    // Makes the host's open command buffer wait on a new shared event until the test (or, at the latest, the watchdog)
    // signals it, so the GPU runs nothing recorded after this until then.
    private static nint HoldGpu(MetalRenderHost host, out IDisposable watchdog)
    {
        var gate = MetalNative.Send(((IMetalImageCacheOwner)host).Device, SelNewSharedEvent);
        Assert.NotEqual(0, gate);
        MetalV2Native.SendEventValue(host.CommandBuffer, SelEncodeWaitForEvent, gate, 1);
        var cancel = new CancellationTokenSource();
        var thread = new Thread(() =>
        {
            if (!cancel.Token.WaitHandle.WaitOne(HeldGpuMilliseconds))
            {
                MetalNative.SendVoid(gate, SelSetSignaledValue, (nint)1);
            }
        }) { IsBackground = true };
        thread.Start();
        watchdog = new HeldGpuWatchdog(cancel, thread);
        return gate;
    }

    private sealed class HeldGpuWatchdog(CancellationTokenSource cancel, Thread thread) : IDisposable
    {
        private int _stopped;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _stopped, 1) != 0) return;
            cancel.Cancel();
            thread.Join();
            cancel.Dispose();
        }
    }
}
