// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Threading;

// A collection stops a spinning loop that calls GcSafePoint.Poll even when the loop's thread never handles its GC
// activation signal. The thread blocks that signal (SIGUSR1), which is what a lost activation amounts to: the runtime
// has marked one pending for the thread and sends it no other. The Libs test host hung that way: a child process
// exited as the signal was delivered, the runtime read the child's pid as the sender and dropped the signal, and a
// stress reader spinning on a stop flag was never stopped while the thread that would set the flag waited for the GC.
public sealed class GcSafePointTests
{
    // macOS values: SIG_BLOCK, SIG_UNBLOCK, SIGUSR1 (the runtime's activation signal there), sigset_t is 32 bits.
    private const int SigBlock = 1;
    private const int SigUnblock = 2;
    private const uint ActivationSignalMask = 1u << (30 - 1);

    [Fact]
    public void ACollectionStopsALoopThatPollsWhileItsActivationSignalIsBlocked()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var perSecond = PureSpinIterationsPerSecond();

        // Control: without a poll the collection cannot finish before the loop has run to its limit.
        var limit = perSecond / 4;
        Assert.Equal(limit, CountAtCollectionEnd(poll: false, limit));

        // With a poll the collection finishes while the loop still runs (it would run for five seconds or more).
        limit = perSecond * 5;
        Assert.True(CountAtCollectionEnd(poll: true, limit) < limit, "the collection waited for a loop that calls GcSafePoint.Poll");
    }

    // The loop's count when GC.Collect returns. The loop publishes it as it goes and when it ends, in code the
    // collection cannot interrupt without the loop's cooperation.
    private static long CountAtCollectionEnd(bool poll, long limit)
    {
        var stop = 0;
        var progress = 0L;
        Exception? failure = null;
        var spinner = new Thread(() =>
        {
            try
            {
                var set = ActivationSignalMask;
                Assert.Equal(0, pthread_sigmask(SigBlock, ref set, IntPtr.Zero));
                try
                {
                    if (poll) PollingSpin(ref stop, ref progress, limit);
                    else PureSpin(ref stop, ref progress, limit);
                }
                finally
                {
                    // The activation the collection sent is delivered here, outside managed code, and clears the
                    // runtime's pending mark for this thread.
                    Assert.Equal(0, pthread_sigmask(SigUnblock, ref set, IntPtr.Zero));
                }
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }) { IsBackground = true, Name = "GcSafePoint spinner" };
        spinner.Start();
        var deadline = Stopwatch.GetTimestamp() + 30 * Stopwatch.Frequency;
        while (Volatile.Read(ref progress) == 0 && spinner.IsAlive)
        {
            Assert.True(Stopwatch.GetTimestamp() < deadline, "the spinner never started its loop");
            Thread.Yield();
        }

        GC.Collect();
        var count = Volatile.Read(ref progress);
        Volatile.Write(ref stop, 1);
        Assert.True(spinner.Join(TimeSpan.FromSeconds(60)));
        Assert.Null(failure);
        return count;
    }

    // Measured with the loop the control spins in, so the limits above are in its time.
    private static long PureSpinIterationsPerSecond()
    {
        var stop = 0;
        var progress = 0L;
        const long Iterations = 50_000_000;
        var start = Stopwatch.GetTimestamp();
        PureSpin(ref stop, ref progress, Iterations);
        var seconds = Math.Max(Stopwatch.GetElapsedTime(start).TotalSeconds, 1e-3);
        return Math.Max((long)(Iterations / seconds), 1_000_000);
    }

    // No call, no allocation, no wait: only an activation signal stops this loop for a collection. Optimized from the
    // first call, so no tier-0 patchpoint (a call into the runtime) runs inside it.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void PureSpin(ref int stop, ref long progress, long limit)
    {
        var count = 0L;
        while (Volatile.Read(ref stop) == 0 && count < limit)
        {
            if ((count & 0xFFFF) == 0) Volatile.Write(ref progress, count + 1);
            count++;
        }

        Volatile.Write(ref progress, count);
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void PollingSpin(ref int stop, ref long progress, long limit)
    {
        var count = 0L;
        while (Volatile.Read(ref stop) == 0 && count < limit)
        {
            GcSafePoint.Poll();
            if ((count & 0xFFFF) == 0) Volatile.Write(ref progress, count + 1);
            count++;
        }

        Volatile.Write(ref progress, count);
    }

    [DllImport("libSystem.dylib")]
    private static extern int pthread_sigmask(int how, ref uint set, IntPtr oldSet);
}
