// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#if SHARPEMU_CPU_MACOS_X64
using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native.Platform;
using Xunit;
using Bridge = SharpEmu.Cpu.DirectExecution.MacOS.X64.PosixFaultBridge;
using Layout = SharpEmu.Cpu.DirectExecution.MacOS.X64.PosixSignalLayout;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The POSIX fault bridge's first install and its warm-up, which test hosts reach from parallel threads (every
/// DirectExecutionBackend installs). Two installs at once used to share one warm-up flag: one installer's warm-up
/// ended while another's was still dispatching its fabricated frame, so that all-zero frame (siginfo null, every
/// register 0) went through the full recovery chain as a real SIGSEGV and was chained to the previous action,
/// resetting SIGSEGV to SIG_DFL; the x64 Libs test host then died with "posix-signal#1: sig=11 rip=0 fault=0
/// access=0 rsp=0". The handlers are process-wide and cannot be removed, so each case runs in its own process.
/// </summary>
public sealed class PosixFaultBridgeInstallTests
{
    private const int SigSegv = 11;
    private const int Installers = 4;
    private const string Completed = "[POSIX-BRIDGE-INSTALL] ok";

    private static readonly FieldInfo SignalTrampoline =
        typeof(Bridge).GetField("_signalTrampoline", BindingFlags.Static | BindingFlags.NonPublic)!;
    private static readonly FieldInfo PreviousActions =
        typeof(Bridge).GetField("_previousActions", BindingFlags.Static | BindingFlags.NonPublic)!;

    private static int _warmUps;
    private static CountdownEvent? _installersInWarmUp;
    private static int _recoveriesOnTheBlockedWarmUp;
    private static ManualResetEventSlim? _blockedWarmUpEntered;
    private static ManualResetEventSlim? _releaseBlockedWarmUp;

    [ThreadStatic]
    private static bool _isBlockedWarmUpThread;

    private static bool IsSupportedHost =>
        RuntimeInformation.ProcessArchitecture == Architecture.X64 && OperatingSystem.IsMacOS();

    private static bool IsWorker => string.Equals(
        Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable), "1", StringComparison.Ordinal);

    [Fact]
    public async Task ConcurrentFirstInstallsWarmUpOnceAndKeepTheRuntimesHandlerChained()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            await RunWorker(nameof(ConcurrentFirstInstallsWarmUpOnceAndKeepTheRuntimesHandlerChained));
            return;
        }

        ConcurrentFirstInstallsWarmUpOnceAndKeepTheRuntimesHandlerChainedInWorker();
    }

    private static unsafe void ConcurrentFirstInstallsWarmUpOnceAndKeepTheRuntimesHandlerChainedInWorker()
    {
        // The runtime's SIGSEGV action before the bridge (SIG_DFL where the runtime takes faults as Mach exceptions).
        var runtimeHandler = CurrentSegvHandler();
        _ = Decline(null);

        // Each installer's warm-up waits for all of them (bounded): installs that are not serialized all meet here.
        using var arrived = new CountdownEvent(Installers);
        _installersInWarmUp = arrived;
        var errors = new ConcurrentQueue<Exception>();
        var threads = new Thread[Installers];
        for (var i = 0; i < threads.Length; i++)
        {
            threads[i] = new Thread(() =>
            {
                try { Bridge.Install(Handlers(&Decline, &WaitForTheOtherInstallers)); }
                catch (Exception exception) { errors.Enqueue(exception); }
            });
            threads[i].Start();
        }
        foreach (var thread in threads) thread.Join();

        Assert.Empty(errors);
        Assert.Equal(1, Volatile.Read(ref _warmUps));
        var trampoline = (nint)SignalTrampoline.GetValue(null)!;
        Assert.Equal(trampoline, CurrentSegvHandler());
        var previous = ((nint[])PreviousActions.GetValue(null)!)[SigSegv];
        Assert.NotEqual(0, previous);
        Assert.Equal(runtimeHandler, *(nint*)previous);
        Assert.NotEqual(trampoline, *(nint*)previous);

        // The runtime still turns a managed null dereference into its exception.
        Assert.Throws<NullReferenceException>(() => LengthOf(null));
        Report();
    }

    [Fact]
    public async Task AWarmUpEndingOnAnotherThreadLeavesThisThreadsFabricatedFrameAWarmUp()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            await RunWorker(nameof(AWarmUpEndingOnAnotherThreadLeavesThisThreadsFabricatedFrameAWarmUp));
            return;
        }

        AWarmUpEndingOnAnotherThreadLeavesThisThreadsFabricatedFrameAWarmUpInWorker();
    }

    private static unsafe void AWarmUpEndingOnAnotherThreadLeavesThisThreadsFabricatedFrameAWarmUpInWorker()
    {
        _ = Decline(null);
        Bridge.Install(Handlers(&Decline, &NoWarmUp));
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        _blockedWarmUpEntered = entered;
        _releaseBlockedWarmUp = release;
        Bridge.UseSharedRecoveryEntriesForTest(
            (nint)(delegate* managed<void*, int>)&BlockTheMarkedWarmUp,
            (nint)(delegate* managed<void*, int>)&CountRecoveriesOnTheMarkedThread);

        Exception? blockedError = null;
        var blocked = new Thread(() =>
        {
            _isBlockedWarmUpThread = true;
            try { Bridge.WarmUpSignalPath(&NoWarmUp); }
            catch (Exception exception) { blockedError = exception; }
        });
        blocked.Start();
        Assert.True(entered.Wait(TimeSpan.FromSeconds(60)), "the blocked warm-up never reached the raw recovery");

        // A whole warm-up on this thread, start to end, while the other thread is inside its dispatch.
        Bridge.WarmUpSignalPath(&NoWarmUp);
        release.Set();
        blocked.Join();

        Assert.Null(blockedError);
        Assert.Equal(0, Volatile.Read(ref _recoveriesOnTheBlockedWarmUp));
        Report();
    }

    [Fact]
    public async Task ADeclinedWarmUpIsNeverChainedAndRefusesTheInstall()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            await RunWorker(nameof(ADeclinedWarmUpIsNeverChainedAndRefusesTheInstall));
            return;
        }

        ADeclinedWarmUpIsNeverChainedAndRefusesTheInstallInWorker();
    }

    private static unsafe void ADeclinedWarmUpIsNeverChainedAndRefusesTheInstallInWorker()
    {
        // The runtime's SIGSEGV action before the bridge (SIG_DFL where the runtime takes faults as Mach exceptions).
        var runtimeHandler = CurrentSegvHandler();
        _ = Decline(null);

        // The raw recovery throws on the fabricated frame, so its dispatch is not recovered.
        var refused = Assert.Throws<InvalidOperationException>(() => Bridge.Install(Handlers(&Throw, &NoWarmUp)));
        Assert.Contains("warm-up", refused.Message);
        // The refusal names what ended the dispatch.
        Assert.Contains("raw recovery refuses the fabricated frame", refused.Message);
        Assert.IsType<InvalidOperationException>(refused.InnerException);
        Assert.Equal(runtimeHandler, CurrentSegvHandler());
        Assert.Throws<NullReferenceException>(() => LengthOf(null));
        Report();
    }

    private static unsafe DirectExecutionFaultHandlers Handlers(
        delegate* managed<void*, int> rawRecovery, delegate* managed<void> warmUp) => new()
    {
        RawRecovery = rawRecovery,
        Recovery = &Decline,
        UnhandledReport = &Decline,
        WarmUp = warmUp,
        TryGetStackBounds = &NoStackBounds,
        HostRspSlotTlsIndex = uint.MaxValue,
        TlsGetValueAddress = 0,
        WorkerAbortStub = 0,
        WorkerAbortEligibleTlsIndex = 0,
    };

    private static unsafe nint CurrentSegvHandler()
    {
        byte* action = stackalloc byte[Layout.SigactionSize];
        new Span<byte>(action, Layout.SigactionSize).Clear();
        Assert.Equal(0, Layout.Sigaction(SigSegv, null, action));
        return *(nint*)action;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int LengthOf(string? text) => text!.Length;

    private static unsafe int Decline(void* exceptionPointers) => 0;

    private static unsafe int Throw(void* exceptionPointers) =>
        throw new InvalidOperationException("raw recovery refuses the fabricated frame");

    private static void NoWarmUp()
    {
    }

    private static unsafe bool NoStackBounds(ulong stackPointer, ulong* bottom, ulong* top)
    {
        *bottom = 0;
        *top = 0;
        return false;
    }

    private static void WaitForTheOtherInstallers()
    {
        Interlocked.Increment(ref _warmUps);
        var arrived = _installersInWarmUp!;
        arrived.Signal();
        arrived.Wait(TimeSpan.FromSeconds(3));
    }

    private static unsafe int BlockTheMarkedWarmUp(void* exceptionPointers)
    {
        if (_isBlockedWarmUpThread)
        {
            _blockedWarmUpEntered!.Set();
            _releaseBlockedWarmUp!.Wait(TimeSpan.FromSeconds(60));
        }

        return 0;
    }

    private static unsafe int CountRecoveriesOnTheMarkedThread(void* exceptionPointers)
    {
        if (_isBlockedWarmUpThread)
        {
            Interlocked.Increment(ref _recoveriesOnTheBlockedWarmUp);
            return -1;
        }

        return 0;
    }

    private static void Report() =>
        File.WriteAllText(Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.FaultWorkerReportVariable)!, Completed);

    private static async Task RunWorker(string method)
    {
        var report = Path.GetTempFileName();
        try
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(PosixFaultBridgeInstallTests), method, report);
            Assert.True(result.Completed, result.Output);
            Assert.True(result.ExitCode == 0, result.Output);
            Assert.True(File.ReadAllText(report) == Completed, result.Output);
        }
        finally
        {
            File.Delete(report);
        }
    }
}
#endif
