// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Diagnostics;
using System.Reflection;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Pthread;

// The fork's side of the condition-wait clock hold: a parked timeout leaves no clock subscription behind when the wait
// ends any other way, an abandoned wait gives back a mutex re-acquisition it was granted, and a host wait with a
// deadline years away still waits in slices.
[Collection(GuestClockHoldCollection.Name)]
public sealed class PthreadCondHoldLifetimeTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(5);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AbandonedParkedConditionWaitUnsubscribesAndGivesBackTheMutex(bool signal)
    {
        const ulong address = 0x4_00E0_0000;
        const ulong cond = address + 0x200, mutex = address + 0x300;
        var memory = new FakeCpuMemory(address, 0x4000);
        var ctx = new CpuContext(memory, Generation.Gen5);
        Init(ctx, cond, mutex);
        var previousThread = GuestThreadExecution.EnterGuestThread(0x741);
        var frame = GuestThreadExecution.EnterImportCallFrame(0x10000, 0x20000, 0x30000);
        var subscribers = ResumedSubscriberCount();
        IGuestThreadBlockWaiter? waiter = null;
        GuestClockHold.Pause();
        try
        {
            ctx[CpuRegister.Rdi] = mutex;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexLock(ctx));
            ctx[CpuRegister.Rdi] = cond;
            ctx[CpuRegister.Rsi] = mutex;
            ctx[CpuRegister.Rdx] = 1000;
            Assert.Equal(0, KernelPthreadCompatExports.PthreadCondTimedwait(ctx));
            Assert.True(GuestThreadExecution.TryConsumeCurrentThreadBlock(out _, out _, out _, out _, out waiter, out _));
            Assert.NotNull(waiter);
            var gate = ConditionGate(cond);
            var parked = waiter.GetType().GetProperty("TimeoutParked")!;
            Assert.True(SpinWait.SpinUntil(() => { lock (gate) return (bool)parked.GetValue(waiter)!; }, Limit));
            Assert.Equal(subscribers + 1, ResumedSubscriberCount());

            if (signal)
            {
                ctx[CpuRegister.Rdi] = cond;
                Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondSignal(ctx));
                // The signal ends the parked timeout and its clock subscription.
                Assert.Equal(subscribers, ResumedSubscriberCount());
                Assert.True(waiter.TryWake());
            }

            waiter.Abandon();
            waiter = null;
            Assert.Equal(subscribers, ResumedSubscriberCount());
        }
        finally
        {
            waiter?.Abandon();
            GuestClockHold.Resume();
            GuestThreadExecution.RestoreImportCallFrame(frame);
            GuestThreadExecution.RestoreGuestThread(previousThread);
        }

        // Neither the release nor the cancelled timeout completes anything any more, and the mutex (granted to the
        // abandoned wait in the signalled case) is free for another thread.
        Thread.Sleep(20);
        var other = GuestThreadExecution.EnterGuestThread(0x742);
        try
        {
            ctx[CpuRegister.Rdi] = mutex;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexTrylock(ctx));
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexUnlock(ctx));
            ctx[CpuRegister.Rdi] = cond;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondDestroy(ctx));
            ctx[CpuRegister.Rdi] = mutex;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexDestroy(ctx));
        }
        finally
        {
            GuestThreadExecution.RestoreGuestThread(other);
        }
    }

    [Fact]
    public async Task HostConditionWaitWithADeadlineYearsAwayCanBeSignalled()
    {
        const ulong address = 0x4_00F0_0000;
        const ulong cond = address + 0x200, mutex = address + 0x300, deadline = address + 0x400;
        var memory = new FakeCpuMemory(address, 0x4000);
        var ctx = new CpuContext(memory, Generation.Gen5);
        Init(ctx, cond, mutex);
        var locked = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var waiting = Task.Run(() =>
        {
            var waitCtx = new CpuContext(memory, Generation.Gen5);
            var thread = GuestThreadExecution.EnterGuestThread(0x743);
            try
            {
                waitCtx[CpuRegister.Rdi] = mutex;
                Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexLock(waitCtx));
                locked.SetResult();
                KernelRuntimeCompatExports.GetClockTime(4, out var seconds, out _);
                // About fifty years at a 1 GHz counter.
                var offset = (long)(85.75 * Math.Pow(2, 64) / 1000 / Stopwatch.Frequency);
                Assert.True(waitCtx.TryWriteUInt64(deadline, (ulong)(seconds + offset)));
                Assert.True(waitCtx.TryWriteUInt64(deadline + 8, 0));
                waitCtx[CpuRegister.Rdi] = cond;
                waitCtx[CpuRegister.Rsi] = mutex;
                waitCtx[CpuRegister.Rdx] = deadline;
                var result = KernelPthreadCompatExports.PosixPthreadCondTimedwait(waitCtx);
                waitCtx[CpuRegister.Rdi] = mutex;
                Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexUnlock(waitCtx));
                return result;
            }
            finally
            {
                GuestThreadExecution.RestoreGuestThread(thread);
            }
        });

        await locked.Task.WaitAsync(Limit);
        var signaller = GuestThreadExecution.EnterGuestThread(0x744);
        try
        {
            ctx[CpuRegister.Rdi] = mutex;
            // Taking the mutex proves the waiter released it inside the wait.
            Assert.True(SpinWait.SpinUntil(() => KernelPthreadCompatExports.PosixPthreadMutexTrylock(ctx) == 0, Limit));
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexUnlock(ctx));
            await Task.Delay(50);
            Assert.False(waiting.IsCompleted);
            ctx[CpuRegister.Rdi] = cond;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondSignal(ctx));
            Assert.Equal(0, await waiting.WaitAsync(Limit));
            ctx[CpuRegister.Rdi] = cond;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondDestroy(ctx));
            ctx[CpuRegister.Rdi] = mutex;
            Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexDestroy(ctx));
        }
        finally
        {
            GuestThreadExecution.RestoreGuestThread(signaller);
        }
    }

    [Fact]
    public async Task MonotonicAbstimeWithANegativeSecondTimesOutDuringAHold()
    {
        const ulong address = 0x4_0100_0000;
        const ulong cond = address + 0x200, mutex = address + 0x300, deadline = address + 0x400;
        var memory = new FakeCpuMemory(address, 0x4000);
        var ctx = new CpuContext(memory, Generation.Gen5);
        Init(ctx, cond, mutex);
        GuestClockHold.Pause();
        try
        {
            // A host-thread wait: the hold overlaps it from the start, and a time already past owes no guest time.
            var waiting = Task.Run(() =>
            {
                var waitCtx = new CpuContext(memory, Generation.Gen5);
                var thread = GuestThreadExecution.EnterGuestThread(0x745);
                try
                {
                    waitCtx[CpuRegister.Rdi] = mutex;
                    Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexLock(waitCtx));
                    Assert.True(waitCtx.TryWriteUInt64(deadline, unchecked((ulong)-1L)));
                    Assert.True(waitCtx.TryWriteUInt64(deadline + 8, 0));
                    waitCtx[CpuRegister.Rdi] = cond;
                    waitCtx[CpuRegister.Rsi] = mutex;
                    waitCtx[CpuRegister.Rdx] = deadline;
                    var result = KernelPthreadCompatExports.PosixPthreadCondTimedwait(waitCtx);
                    waitCtx[CpuRegister.Rdi] = mutex;
                    Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexUnlock(waitCtx));
                    return result;
                }
                finally
                {
                    GuestThreadExecution.RestoreGuestThread(thread);
                }
            });
            Assert.Equal(60, await waiting.WaitAsync(Limit));
        }
        finally
        {
            GuestClockHold.Resume();
            ctx[CpuRegister.Rdi] = cond;
            KernelPthreadCompatExports.PosixPthreadCondDestroy(ctx);
            ctx[CpuRegister.Rdi] = mutex;
            KernelPthreadCompatExports.PosixPthreadMutexDestroy(ctx);
        }
    }

    [Theory]
    [InlineData(long.MaxValue / 2, 250, 250)]
    [InlineData(long.MaxValue, 250, 250)]
    [InlineData(0L, 250, 0)]
    [InlineData(-5L, 250, 0)]
    public void HostWaitSliceNeverOverflowsForADistantDeadline(long remaining, int slice, int expected)
    {
        var method = typeof(KernelPthreadCompatExports).GetMethod("HostWaitSliceMilliseconds",
            BindingFlags.Static | BindingFlags.NonPublic)!;
        Assert.Equal(expected, (int)method.Invoke(null, [remaining, slice])!);
        // A millisecond and a tick round up to two milliseconds; a slice bounds every result.
        Assert.Equal(2, (int)method.Invoke(null, [Stopwatch.Frequency / 1000 + 1, slice])!);
    }

    private static void Init(CpuContext ctx, ulong cond, ulong mutex)
    {
        var attr = cond - 0x100;
        ctx[CpuRegister.Rdi] = attr;
        Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondattrInit(ctx));
        ctx[CpuRegister.Rsi] = 4;
        Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondattrSetclock(ctx));
        ctx[CpuRegister.Rdi] = cond;
        ctx[CpuRegister.Rsi] = attr;
        Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondInit(ctx));
        ctx[CpuRegister.Rdi] = attr;
        Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadCondattrDestroy(ctx));
        ctx[CpuRegister.Rdi] = mutex;
        ctx[CpuRegister.Rsi] = 0;
        Assert.Equal(0, KernelPthreadCompatExports.PosixPthreadMutexInit(ctx));
    }

    private static object ConditionGate(ulong address)
    {
        var states = (IDictionary)typeof(KernelPthreadCompatExports).GetField("_condStates",
            BindingFlags.Static | BindingFlags.NonPublic)!.GetValue(null)!;
        var state = states[address]!;
        return state.GetType().GetProperty("SyncRoot")!.GetValue(state)!;
    }

    private static int ResumedSubscriberCount()
    {
        var field = typeof(GuestClockHold).GetField("Resumed", BindingFlags.Static | BindingFlags.NonPublic)!;
        return (field.GetValue(null) as Delegate)?.GetInvocationList().Length ?? 0;
    }
}
