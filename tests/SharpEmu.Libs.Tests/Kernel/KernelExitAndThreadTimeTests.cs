// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.LibcInternal;
using SharpEmu.Libs.Tests.Gpu.GpuCommands;
using SharpEmu.Libs.Tests.LibcInternal;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

public sealed class KernelExitAndThreadTimeTests
{
    private const ulong MemoryBase = 0x1_0000_0000;

    private static CpuContext NewContext() => new(new FakeCpuMemory(MemoryBase, 0x20000), Generation.Gen5);

    [Fact]
    public void ExitAndUnderscoreExitEndTheHostSessionWithTheGuestStatus()
    {
        if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_EXIT_TERMINATES"), "0", StringComparison.Ordinal))
        {
            return; // disabled by the environment
        }

        var previous = KernelExports.GuestExitTermination;
        var seen = new List<int>();
        KernelExports.GuestExitTermination = seen.Add;
        try
        {
            var ctx = NewContext();
            ctx[CpuRegister.Rdi] = 3;
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_OK, KernelExports.Exit(ctx));
            Assert.True(GuestThreadExecution.TryConsumeCurrentEntryExit(out _, out var reason));
            Assert.Equal("exit", reason);

            ctx[CpuRegister.Rdi] = 5;
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_OK, KernelExports.UnderscoreExit(ctx));
            Assert.True(GuestThreadExecution.TryConsumeCurrentEntryExit(out _, out reason));
            Assert.Equal("_exit", reason);
            Assert.Equal(new[] { 3, 5 }, seen);
        }
        finally
        {
            KernelExports.GuestExitTermination = previous;
        }
    }

    // On the console each of these ends the whole title at once. Ending the calling thread alone ran its destructors on
    // state the title had just given up on, and the title crashed in them, far from the cause.
    [Theory]
    [InlineData("sceKernelDebugRaiseException", 0xA0020008UL, "sceKernelDebugRaiseException(0xA0020008)")]
    [InlineData("sceKernelDebugRaiseExceptionOnReleaseMode", 0xA0020008UL, "sceKernelDebugRaiseExceptionOnReleaseMode(0xA0020008)")]
    [InlineData("abort", 0UL, "abort()")]
    [InlineData("raise", 6UL, "raise(SIGABRT)")]
    [InlineData("raise", 11UL, "raise(11) with the default action")]
    [InlineData("__stack_chk_fail", 0UL, "__stack_chk_fail (a function overwrote its stack frame)")]
    public void AGuestAbortEndsTheTitleNamesItselfAndRunsNoDestructor(string call, ulong argument, string expected)
    {
        if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_EXIT_TERMINATES"), "0", StringComparison.Ordinal))
        {
            return; // disabled by the environment
        }

        Func<CpuContext, int> export = call switch
        {
            "sceKernelDebugRaiseException" => KernelRuntimeCompatExports.KernelDebugRaiseException,
            "sceKernelDebugRaiseExceptionOnReleaseMode" => KernelRuntimeCompatExports.KernelDebugRaiseExceptionOnReleaseMode,
            "abort" => KernelExports.Abort,
            "raise" => KernelPosixCompatExports.Raise,
            _ => KernelRuntimeCompatExports.StackCheckFail,
        };
        // A thread of its own: the destructors belong to it.
        RunOnThread(() =>
        {
            var scheduler = new LibcInternalThreadAtexitTests.RecordingScheduler();
            var previousScheduler = GuestThreadExecution.OverrideSchedulerForCurrentThread(scheduler);
            var previousTermination = KernelExports.GuestExitTermination;
            var ended = 0;
            KernelExports.GuestExitTermination = _ => ended++;
            HostSessionControl.ResetShutdownRequest();
            try
            {
                var ctx = NewContext();
                RegisterDestructor(ctx);
                ctx[CpuRegister.Rdi] = argument;
                ctx[CpuRegister.Rsi] = 0;
                _ = export(ctx);

                Assert.True(GuestThreadExecution.TryConsumeCurrentEntryExit(out _, out _));
                Assert.Equal(1, ended);
                Assert.True(HostSessionControl.GameStoppedItself);
                Assert.StartsWith(expected + " on thread ", HostSessionControl.FailureReason, StringComparison.Ordinal);

                // What the scheduler does once the calling thread has unwound.
                GuestThreadExecution.NotifyGuestThreadEntryReturned(ctx);
                Assert.Empty(scheduler.Calls);
            }
            finally
            {
                KernelExports.GuestExitTermination = previousTermination;
                HostSessionControl.ResetShutdownRequest();
                GuestThreadExecution.OverrideSchedulerForCurrentThread(previousScheduler);
            }
        });
    }

    [Fact]
    public void AThreadThatReturnsStillRunsItsDestructors()
    {
        RunOnThread(() =>
        {
            var scheduler = new LibcInternalThreadAtexitTests.RecordingScheduler();
            var previousScheduler = GuestThreadExecution.OverrideSchedulerForCurrentThread(scheduler);
            try
            {
                var ctx = NewContext();
                RegisterDestructor(ctx);
                GuestThreadExecution.NotifyGuestThreadEntryReturned(ctx);
                Assert.Equal([(0x1000UL, 0xAUL)], scheduler.Calls);
            }
            finally
            {
                GuestThreadExecution.OverrideSchedulerForCurrentThread(previousScheduler);
            }
        });
    }

    [Fact]
    public void OnlyTheFirstFailureOfARunningSessionIsRecorded()
    {
        HostSessionControl.ResetShutdownRequest();
        try
        {
            HostSessionControl.ReportFailure("the GPU device was lost");
            HostSessionControl.ReportGameAbort("abort()");
            Assert.Equal("the GPU device was lost", HostSessionControl.FailureReason);
            Assert.False(HostSessionControl.GameStoppedItself);
        }
        finally
        {
            HostSessionControl.ResetShutdownRequest();
        }
    }

    private static void RegisterDestructor(CpuContext ctx)
    {
        // As the module manager does before a guest thread runs: it installs the hook that runs the destructors.
        System.Runtime.CompilerServices.RuntimeHelpers.RunClassConstructor(typeof(KernelPthreadBarrierCancelCompatExports).TypeHandle);
        ctx[CpuRegister.Rdi] = 0x1000;
        ctx[CpuRegister.Rsi] = 0xA;
        ctx[CpuRegister.Rdx] = MemoryBase;
        Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_OK, LibcInternalExports.LibcInternalThreadAtexit(ctx));
    }

    private static void RunOnThread(Action body)
    {
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                body();
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        });
        thread.Start();
        thread.Join();
        if (failure is not null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failure).Throw();
        }
    }

    [Fact]
    public void PthreadGetCpuClockIdAnswersForTheCallingThreadOnly()
    {
        var ctx = NewContext();
        const ulong ClockIdAddress = MemoryBase + 0x100;
        ctx[CpuRegister.Rdi] = KernelPthreadState.GetCurrentThreadHandle();
        ctx[CpuRegister.Rsi] = ClockIdAddress;
        Assert.Equal(0, KernelRuntimeCompatExports.PthreadGetCpuClockId(ctx));
        Span<byte> value = stackalloc byte[4];
        Assert.True(ctx.Memory.TryRead(ClockIdAddress, value));
        Assert.Equal(14, BitConverter.ToInt32(value)); // CLOCK_THREAD_CPUTIME_ID

        ctx[CpuRegister.Rdi] = KernelPthreadState.GetCurrentThreadHandle() + 0x1000;
        Assert.NotEqual(0, KernelRuntimeCompatExports.PthreadGetCpuClockId(ctx));
    }

    [Fact]
    public void CommandStreamWorkerRunsAtUserInteractiveQos()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return; // QoS classes are a Darwin concept
        }

        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var worker = new CommandStreamWorker(queue, host, () => false, true, "qos check");
        worker.Start();
        try
        {
            var wait = System.Diagnostics.Stopwatch.StartNew();
            while (worker.WorkerQosClass == 0 && wait.Elapsed < TimeSpan.FromSeconds(30))
            {
                Thread.Sleep(1);
            }

            // 0x21 is QOS_CLASS_USER_INTERACTIVE, read back from the worker thread itself.
            Assert.Equal(0x21u, worker.WorkerQosClass);
        }
        finally
        {
            worker.Stop();
        }
    }

    [Fact]
    public void LargeMemsetFillsTheWholeRangeWithTheByte()
    {
        var ctx = NewContext();
        const ulong Destination = MemoryBase + 0x1000;
        ctx[CpuRegister.Rdi] = Destination;
        ctx[CpuRegister.Rsi] = 0xAB;
        ctx[CpuRegister.Rdx] = 0x10000;
        Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_OK, KernelMemoryCompatExports.Memset(ctx));
        Assert.Equal(Destination, ctx[CpuRegister.Rax]);
        var bytes = new byte[0x10000];
        Assert.True(ctx.Memory.TryRead(Destination, bytes));
        Assert.All(bytes, b => Assert.Equal(0xAB, b));
        var after = new byte[1];
        Assert.True(ctx.Memory.TryRead(Destination + 0x10000, after));
        Assert.Equal(0, after[0]);
    }
}
