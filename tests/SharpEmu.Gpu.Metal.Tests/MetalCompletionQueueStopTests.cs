// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The completion thread on a stop and while the worker's waits are cancelled. A queue of its own on a shared event only
/// the test signals (no completion handler: nothing else can move it).
/// </summary>
public sealed class MetalCompletionQueueStopTests(ITestOutputHelper output)
{
    private static readonly nint SelNewSharedEvent = MetalNative.Selector("newSharedEvent");
    private static readonly nint SelSetSignaledValue = MetalNative.Selector("setSignaledValue:");
    private static readonly nint SelRelease = MetalNative.Selector("release");

    // Work for a serial nothing will ever signal is pending when the queue is disposed. The thread used to spin on the
    // event until it reached that serial, past the 2 s join, and the host then released the event under it. Now what was
    // reached runs, the rest is dropped and counted, the thread ends, and Stop says so before anything is released.
    [Fact]
    public void DisposingWithWorkForASerialNeverSignalledEndsTheThreadAndCountsTheDroppedWork()
    {
        if (!RequireDevice()) return;
        var sharedEvent = MetalNative.Send(Device.Value, SelNewSharedEvent);
        Assert.NotEqual(0, sharedEvent);
        var queue = new MetalCompletionQueue(sharedEvent, bindHandler: false);
        var ran = 0;
        var stopped = false;
        try
        {
            queue.Enqueue(1, () => Interlocked.Increment(ref ran));
            queue.Enqueue(5, () => Interlocked.Add(ref ran, 100));
            queue.Publish(5);
            MetalNative.SendVoid(sharedEvent, SelSetSignaledValue, (nint)1);
            var reached = Stopwatch.StartNew();
            while (Volatile.Read(ref ran) == 0 && reached.ElapsedMilliseconds < 5000)
            {
                Thread.Sleep(1);
            }

            Assert.Equal(1, Volatile.Read(ref ran));
            var disposing = Stopwatch.StartNew();
            stopped = queue.Stop();
            disposing.Stop();
            output.WriteLine($"dispose_ms={disposing.ElapsedMilliseconds} stopped={stopped} dropped={queue.DroppedAtStop} ran={ran}");
            Assert.True(stopped, $"the completion thread was still running {disposing.ElapsedMilliseconds} ms into Dispose");
            Assert.InRange(disposing.ElapsedMilliseconds, 0, MetalCompletionQueue.StopGraceMilliseconds + 900);
            Assert.Equal(1, queue.DroppedAtStop);
            Assert.Equal(1, Volatile.Read(ref ran));
            Assert.Equal(0, queue.PendingCount);
        }
        finally
        {
            // A thread still running would read the event: it is left allocated then, as the host leaves it. A second
            // Stop returns the first one's answer.
            if (queue.Stop())
            {
                MetalNative.SendVoid(sharedEvent, SelRelease);
            }
        }
    }

    // CancelWaits is for the worker. The completion thread used to honour it too: its wait for the event returned at once,
    // so it went round its loop as fast as it could for as long as the waits stayed cancelled. It parks instead, and a
    // signal after ResumeWaits still runs the work.
    [Fact]
    public void TheCompletionThreadParksWhileTheWorkersWaitsAreCancelled()
    {
        if (!RequireDevice()) return;
        var sharedEvent = MetalNative.Send(Device.Value, SelNewSharedEvent);
        Assert.NotEqual(0, sharedEvent);
        var queue = new MetalCompletionQueue(sharedEvent, bindHandler: false);
        using var ran = new ManualResetEventSlim();
        try
        {
            queue.Enqueue(3, ran.Set);
            queue.Publish(3);
            Thread.Sleep(100);
            _ = queue.TakeWaitProfile();
            (long Ready, long Waited, double WaitMilliseconds, double WakeMilliseconds) cancelled;
            queue.CancelWaits();
            try
            {
                Thread.Sleep(300);
                cancelled = queue.TakeWaitProfile();
            }
            finally
            {
                queue.ResumeWaits();
            }

            output.WriteLine($"while cancelled: waits={cancelled.Waited} ready={cancelled.Ready}");
            Assert.True(cancelled.Waited <= 3, $"the completion thread went round {cancelled.Waited} times in 300 ms of cancelled waits");
            Assert.False(ran.IsSet);
            MetalNative.SendVoid(sharedEvent, SelSetSignaledValue, (nint)3);
            Assert.True(ran.Wait(3000), "the work did not run after the waits resumed and the event reached it");
        }
        finally
        {
            if (queue.Stop())
            {
                MetalNative.SendVoid(sharedEvent, SelRelease);
            }
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("The completion queue runs on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
