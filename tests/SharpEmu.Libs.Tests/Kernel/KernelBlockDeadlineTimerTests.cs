// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Diagnostics;
using System.Reflection;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Cpu;
using Xunit;
using Equeue = SharpEmu.Libs.Kernel.KernelEventQueueCompatExports;

namespace SharpEmu.Libs.Tests.Kernel;

// The fork serves a blocked guest thread's deadline with one GuestTimerService timer (upstream sweeps deadlines from its
// scheduler). The upstream-derived tests drive the same per-thread check by hand (BlockedGuestThread.AttachBlockedWaiter);
// these pin that the timers themselves time a wait out on its own deadline and in guest time across a clock hold.
[Collection(GuestClockHoldCollection.Name)]
public sealed class KernelBlockDeadlineTimerTests
{
    private const ulong Base = 0x6_5100_0000; // KernelWaitParityTests.CreateQueue writes its handle there.
    private const BindingFlags PrivateInstance = BindingFlags.NonPublic | BindingFlags.Instance;

    [GuestExecutionTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void DeadlineTimerTimesOutInGuestTime(bool hold)
    {
        const ulong thread = 0x951;
        const uint timeoutUsec = 50_000;
        var ctx = new CpuContext(new FakeCpuMemory(Base, 4096), Generation.Gen5);
        var handle = KernelWaitParityTests.CreateQueue(ctx);
        using var backend = new DirectExecutionBackend(new ModuleManager());
        var type = typeof(DirectExecutionBackend);
        var gate = type.GetField("_guestThreadGate", PrivateInstance)!.GetValue(backend)!;
        var threads = (IDictionary)type.GetField("_guestThreads", PrivateInstance)!.GetValue(backend)!;
        bool Ready()
        {
            lock (gate)
            {
                var record = threads[thread]!;
                return record.GetType().GetProperty("State")!.GetValue(record)!.ToString() == "Ready";
            }
        }

        if (hold) GuestClockHold.Pause();
        try
        {
            var start = GuestClockHold.GuestStopwatchTicks();
            var hostStart = Stopwatch.GetTimestamp();
            IGuestThreadBlockWaiter waiter;
            var previous = GuestThreadExecution.EnterGuestThread(thread);
            var frame = GuestThreadExecution.EnterImportCallFrame(0x10000, 0x20000, 0x30000);
            try
            {
                KernelWaitParityTests.SetWait(ctx, handle, Base + 0x100, Base + 0x200, timeoutUsec);
                Assert.Equal(0, Equeue.KernelWaitEqueue(ctx));
                Assert.True(GuestThreadExecution.TryConsumeCurrentThreadBlock(out _, out _, out var valid,
                    out var key, out var staged, out var deadline));
                Assert.True(valid);
                waiter = Assert.IsAssignableFrom<IGuestThreadBlockWaiter>(staged);
                backend.AttachBlockedWaiter(thread, waiter, deadline, key, deadlineTimers: true);
            }
            finally
            {
                GuestThreadExecution.RestoreImportCallFrame(frame);
                GuestThreadExecution.RestoreGuestThread(previous);
            }

            var record = threads[thread]!;
            // Keep execution ownership here so the dispatcher can mark Ready without running guest code.
            record.GetType().GetProperty("ExecutorActive")!.SetValue(record, true);
            type.GetMethod("StartReadyThreadDispatcher", PrivateInstance)!.Invoke(backend, null);
            if (hold)
            {
                // The timer fires at the host deadline while the clock stands still: the wait owes guest time.
                Thread.Sleep(150);
                Assert.False(Ready());
                GuestClockHold.Resume();
            }

            Assert.True(SpinWait.SpinUntil(Ready, 5000));
            Assert.True(Stopwatch.GetElapsedTime(start, GuestClockHold.GuestStopwatchTicks()) >= TimeSpan.FromMicroseconds(timeoutUsec));
            Assert.True(Stopwatch.GetElapsedTime(hostStart) >= TimeSpan.FromMicroseconds(timeoutUsec));
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_ERROR_TIMED_OUT, waiter.Resume());
        }
        finally
        {
            if (GuestClockHold.Paused) GuestClockHold.Resume();
            type.GetMethod("StopReadyThreadDispatcher", PrivateInstance)!.Invoke(backend, null);
            foreach (var entry in threads.Values) entry!.GetType().GetProperty("ExecutorActive")!.SetValue(entry, false);
            ctx[CpuRegister.Rdi] = handle;
            Equeue.KernelDeleteEqueue(ctx);
        }
    }
}
