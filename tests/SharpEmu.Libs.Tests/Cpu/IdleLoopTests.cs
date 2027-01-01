// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Kernel;
using SharpEmu.Tests.Shared;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed unsafe class IdleLoopTests : IDisposable
{
    private const int CodeBytes = 4096;
    private const ulong CodeArea = 0x100_0000_0000;
    private const int DataBytes = 4096;
    private const int StackBytes = 8192;
    private const ulong ShortPauseTicks = 1000;
    private const int LockOffset = 0;
    private const int WorkOffset = 8;
    private const int DoneOffset = 16;
    private const int JobOffset = 24;
    private const int OutputOffset = 1024;
    private const int ResultOffset = 1024;
    private const int FlagsOffset = 15 * sizeof(ulong);
    private const int ResultBytes = 768;

    private static readonly AssemblerRegister64[] _checkedRegisters = [rax, rcx, rdx, rbx, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15];

    private readonly byte* _code;
    private readonly byte* _data;
    private readonly byte* _stack;
    private readonly EmittedCodeCaller _caller = new();
    private ulong _codeEnd;

    public IdleLoopTests()
    {
        // Stubs go within 2 GB of the call they serve. Where the host puts memory on its own there may be no room for them.
        _code = (byte*)DirectExecutionBackend.TryAllocateNear(CodeArea, CodeBytes + DataBytes + StackBytes);
        Assert.True(_code != null);
        _data = _code + CodeBytes;
        _stack = _data + DataBytes;
    }

    public void Dispose()
    {
        _caller.Dispose();
        HostMemory.Free(_code, 0, HostMemory.MEM_RELEASE);
    }

    [GuestExecutionFact]
    public void FindsTheCallOfAPollingLoopAndTheCallThatRunsWork()
    {
        var loop = Prove(static (a, poll, work) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.call(poll);
            a.test(al, al);
            a.je(again);
            a.call(work);
            a.jmp(again);
        }, PollUnderLock, out var labels, out var reason);

        Assert.Equal("", reason);
        Assert.Equal([labels.Start], loop!.WaitCalls);
        Assert.Equal([labels.Start + 9], loop.WorkCalls);
    }

    [GuestExecutionFact]
    public void WaitsOnlyWhereTheLoopHoldsNoLock()
    {
        var loop = Prove(static (a, poll, work) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.xor(eax, eax);
            a.mov(ecx, 1);
            a.@lock.cmpxchg(__qword_ptr[rbx + LockOffset], rcx);
            a.jne(again);
            a.call(poll);
            a.xor(eax, eax);
            a.xchg(__qword_ptr[rbx + LockOffset], rax);
            a.call(work);
            a.jmp(again);
        }, ReadWork, out var labels, out var reason);

        Assert.Equal("", reason);
        Assert.Equal(1, loop!.WaitCalls.Length);
        Assert.Equal(labels.Second, loop.WaitCalls[0]);
    }

    [GuestExecutionFact]
    public void RefusesALoopThatCallsOnlyWhileItHoldsALock()
    {
        Assert.Null(Prove(static (a, poll, _) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.xor(eax, eax);
            a.mov(ecx, 1);
            a.@lock.cmpxchg(__qword_ptr[rbx + LockOffset], rcx);
            a.jne(again);
            a.call(poll);
            a.xor(eax, eax);
            a.xchg(__qword_ptr[rbx + LockOffset], rax);
            a.jmp(again);
        }, ReadWork, out _, out var reason));
        Assert.Contains("holds a lock", reason);
    }

    [GuestExecutionFact]
    public void RefusesALoopThatMakesProgress()
    {
        Assert.Null(Prove(static (a, poll, _) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.call(poll);
            a.inc(r12);
            a.jmp(again);
        }, ReadWork, out _, out var reason));
        Assert.Equal("no repetition", reason);
    }

    [GuestExecutionFact]
    public void RefusesALoopThatWaitsOnlyForTime()
    {
        Assert.Null(Prove(static (a, poll, _) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.call(poll);
            a.cmp(eax, r13d);
            a.jne(again);
            a.ret();
        }, static a => { a.rdtsc(); a.ret(); }, out _, out var reason));
        Assert.Contains("only for time", reason);
    }

    // A job system that has no `pause` in its wait: it looks for work, watches the clock for a moment and looks again.
    [GuestExecutionTheory]
    [InlineData(ShortPauseTicks / 2, false, "")]
    [InlineData(ShortPauseTicks, false, "")]
    // A wait for a time that is further away is a timer, which must not go off late.
    [InlineData(ShortPauseTicks + 1, false, "no call in the loop")]
    // The clock only runs for a thread that looks at nothing else.
    [InlineData(ShortPauseTicks / 2, true, "no call in the loop")]
    public void ALoopMayWatchTheClockForAShortPause(ulong ticks, bool looksAtMemoryMeanwhile, string refusal)
    {
        var loop = Prove((a, poll, work) =>
        {
            var again = a.CreateLabel();
            var pausing = a.CreateLabel();
            a.Label(ref again);
            a.call(poll);
            a.test(al, al);
            a.je(pausing);
            a.call(work);
            a.jmp(again);
            a.Label(ref pausing);
            EmitPause(a, ticks, looksAtMemoryMeanwhile);
            a.jmp(again);
        }, PollUnderLock, out var labels, out var reason);

        Assert.StartsWith(refusal, reason);
        if (refusal.Length != 0)
        {
            Assert.Null(loop);
            return;
        }

        Assert.Equal("", reason);
        Assert.Equal([labels.Start], loop!.WaitCalls);
        Assert.Equal([labels.Second], loop.WorkCalls);
        Assert.Equal(ShortPauseTicks, loop.PausedTicks);
    }

    // A wait written into a function that calls nothing meanwhile. Only translated code comes out for a clock read.
    [GuestExecutionTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALoopWithoutACallWaitsAtItsClockRead(bool clockReads)
    {
        var loop = Prove(static (a, _, _) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            EmitPause(a, ShortPauseTicks / 2, looksAtMemoryMeanwhile: false);
            a.cmp(__qword_ptr[rbx + WorkOffset], 0);
            a.je(again);
            a.ret();
        }, ReadWork, out var labels, out var reason, clockReads);

        if (!clockReads)
        {
            Assert.Null(loop);
            Assert.StartsWith("no call in the loop", reason);
            return;
        }

        Assert.Equal("", reason);
        Assert.True(loop!.WaitsAtClock);
        Assert.Equal(2, loop.WaitCalls.Length);
        Assert.Equal(labels.Start, loop.WaitCalls[0]);
        Assert.Empty(loop.WorkCalls);
        Assert.Empty(loop.RoundCalls);
    }

    [GuestExecutionFact]
    public void RefusesALoopThatLeavesGuestCode()
    {
        Assert.Null(Prove(static (a, poll, _) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.call(poll);
            a.jmp(again);
        }, static a => { a.mov(rax, 0x7FF0_0000_0000); a.jmp(rax); }, out _, out var reason));
        Assert.Contains("left guest code", reason);
    }

    [GuestExecutionTheory]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(100_000, false)]
    public void SeesWorkThatTheCallRunsByItself(int pending, bool waits)
    {
        var loop = Prove(static (a, poll, _) =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            a.call(poll);
            a.jmp(again);
        }, static a =>
        {
            var idle = a.CreateLabel();
            a.cmp(__qword_ptr[rbx + WorkOffset], 0);
            a.je(idle);
            a.dec(__qword_ptr[rbx + WorkOffset]);
            a.inc(__qword_ptr[rbx + DoneOffset]);
            a.call(__qword_ptr[rbx + JobOffset]);
            a.Label(ref idle);
            a.ret();
        }, out var labels, out var reason);
        Assert.Equal("", reason);
        Assert.Equal([labels.Start], loop!.WaitCalls);
        Assert.Empty(loop.WorkCalls);

        *(long*)(_data + WorkOffset) = pending;
        *(ulong*)(_data + JobOffset) = _codeEnd - 2;
        Assert.Equal(waits, IdleLoopProver.StillWaits(
            CreateMachine(loop.WaitCalls[0]), loop.Instructions, (ulong)_stack, (ulong)_stack + StackBytes));
    }

    [GuestExecutionTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void WaitingKeepsEveryRegister(bool worked)
    {
        Assert.True(IdleWaitHooks.IsSupported);
        var calls = AssembleRegisterCheck(worked);
        var result = (ulong)_data + OutputOffset + ResultOffset;
        _caller.Call((nint)_code);
        var expected = new Span<byte>((void*)result, ResultBytes).ToArray();
        Assert.True(IdleWaitHooks.TryInstall(new IdleLoop(1_000_000, [calls[^1]], calls[..^1]), new IdleWaitHooks.Policy(0, 0, 1, 100, 100)));
        var before = IdleWaitHooks.CountSleeps();
        for (var round = 0; round < 20; round++)
        {
            new Span<byte>((void*)result, ResultBytes).Clear();
            _caller.Call((nint)_code);
            Assert.Equal(expected, new Span<byte>((void*)result, ResultBytes).ToArray());
        }

        var sleeps = IdleWaitHooks.CountSleeps() - before;
        if (worked) Assert.Equal(0, sleeps);
        else Assert.InRange(sleeps, 1, 19);
    }

    // macOS ends an ordinary 2.5 ms sleep 1.3 ms late, and a parked worker's next job waits for that.
    [GuestExecutionFact]
    public void AShortSleepIsNotCoalesced()
    {
        var routine = IdleWaitHooks.AddressOf(HostRuntimeFunction.SleepHundredNanoseconds);
        if (routine == 0) return;
        const int microseconds = 2500;
        long word = 0;
        var wordAddress = (ulong)&word;
        Assemble(a =>
        {
            a.mov(rcx, microseconds * 10ul);
            a.mov(rdx, wordAddress);
            a.mov(rax, routine);
            a.sub(rsp, 40);
            a.call(rax);
            a.add(rsp, 40);
            a.ret();
            return [];
        });
        _caller.Call((nint)_code);
        word = 0;
        var late = new double[40];
        var queue = 0L;
        // A busy host ends a whole batch late now and then. Coalescing makes every batch late, so one good batch settles it.
        const int batches = 10;
        var quarters = new List<double>(batches);
        do
        {
            for (var round = 0; round < late.Length; round++)
            {
                var start = Stopwatch.GetTimestamp();
                _caller.Call((nint)_code);
                late[round] = Stopwatch.GetElapsedTime(start).TotalMicroseconds - microseconds;
                if (queue == 0) queue = word;
            }

            Assert.All(late, static microsecondsLate => Assert.True(microsecondsLate >= 0, $"{microsecondsLate} us"));
            Array.Sort(late);
            quarters.Add(late[late.Length / 4]);
        }
        while (quarters[^1] >= 400 && quarters.Count < batches);

        // Translated code sleeps on a timer that the host keeps itself.
        Assert.Equal(GuestExecution.IsTranslated, queue == 0);
        Assert.Equal(queue, word);
        Assert.True(quarters[^1] < 400,
            $"in every batch a quarter of the sleeps ended this many us late or later: {string.Join(", ", quarters.Select(static quarter => $"{quarter:F0}"))}");
    }

    [GuestExecutionFact]
    public void ASleepingThreadShowsItsRegistersAndCanBeKeptAwake()
    {
        Assert.True(IdleWaitHooks.IsSupported);
        var call = AssembleRegisterCheck(false)[0];
        var code = (nint)_code;
        _caller.Call(code);
        var savedFlags = *(uint*)(_data + OutputOffset + ResultOffset + FlagsOffset);
        Assert.True(IdleWaitHooks.TryInstall(new IdleLoop(1_000_000, [call], []), new IdleWaitHooks.Policy(0, 0, 1, 5000, 5000)));
        var stopping = false;
        var rounds = 0;
        var thread = new Thread(() =>
        {
            while (!Volatile.Read(ref stopping))
            {
                GcSafePoint.Poll();
                _caller.Call(code);
                Interlocked.Increment(ref rounds);
            }
        });
        try
        {
            thread.Start();
            var state = new GuestMachineState();
            IdleWaitHooks.Sleeper sleeper = default;
            var index = -1;
            Assert.True(SpinWait.SpinUntil(
                () => IdleWaitHooks.TryFindSleeper(ref index) &&
                    IdleWaitHooks.TryReadSleeper(index, state, out sleeper) && sleeper.WaitCall == call, 5000));

            Assert.Equal(call, state.InstructionPointer);
            Assert.Equal(1_000_000, sleeper.Instructions);
            Assert.Equal(call + 5, *(ulong*)(state.Registers[4] - sizeof(ulong)));
            Assert.Equal((savedFlags >> 8 & 0xFF | (savedFlags & 1) << 11) & GuestCodeInterpreter.StatusFlags, state.Flags & GuestCodeInterpreter.StatusFlags);
            for (var checkedIndex = 0; checkedIndex < _checkedRegisters.Length; checkedIndex++)
            {
                Assert.Equal(Pattern(checkedIndex), state.Registers[((Register)_checkedRegisters[checkedIndex]).GetNumber()]);
            }

            Assert.Equal(Enumerable.Range(100, state.Vectors.Length).Select(Pattern), state.Vectors);

            IdleWaitHooks.AllowSleep(index, call, false);
            Assert.True(SpinWait.SpinUntil(() => IdleWaitHooks.CountSleepers(call) == 0, 5000));
            var sleeps = IdleWaitHooks.CountSleeps();
            var before = Volatile.Read(ref rounds);
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref rounds) > before + 1000, 5000));
            Assert.Equal(sleeps, IdleWaitHooks.CountSleeps());
            IdleWaitHooks.AllowSleep(index, call, true);
            Assert.True(SpinWait.SpinUntil(() => IdleWaitHooks.CountSleepers(call) == 1, 5000));
        }
        finally
        {
            Volatile.Write(ref stopping, true);
            if (thread.IsAlive) thread.Join();
        }
    }

    // A round that makes a work call never sleeps, so whoever looks for its reason must be able to see the loop. Translated
    // code shows a thread at a jump or a call back, and most of those of such a round lead to the stubs.
    [GuestExecutionFact]
    public Task EveryLookAtAnInstalledLoopSeesTheLoop() => BlockedWindowExecutionTests.WithFaultHandler(
        typeof(IdleLoopTests), nameof(EveryLookAtAnInstalledLoopSeesTheLoop), LookAtAnInstalledLoop);

    private void LookAtAnInstalledLoop()
    {
        const int stopOffset = 32;
        const int looks = 2000;
        // The stubs of a first call make their room above it. The loop goes above that, so that its calls go back to its stubs.
        var first = Assemble(static a =>
        {
            var call = a.CreateLabel();
            var target = a.CreateLabel();
            a.Label(ref call);
            a.call(target);
            a.Label(ref target);
            a.ret();
            return [call];
        });
        Assert.True(IdleWaitHooks.TryInstall(new IdleLoop(2, [first[0]], []), IdleWaitHooks.SingleWaiter));
        var stubs = StubOf(first[0]);
        var code = (byte*)DirectExecutionBackend.TryAllocateNear(stubs + CodeBytes * 256, CodeBytes);
        Assert.True((ulong)code > stubs);
        var calls = AssembleAt(code, a =>
        {
            var again = a.CreateLabel();
            var wait = a.CreateLabel();
            var work = a.CreateLabel();
            var poll = a.CreateLabel();
            a.push(rbx);
            a.mov(rbx, (ulong)_data);
            a.Label(ref again);
            a.nop();
            a.Label(ref wait);
            a.call(poll);
            a.nop();
            a.Label(ref work);
            a.call(poll);
            a.cmp(__dword_ptr[rbx + stopOffset], 0);
            a.je(again);
            a.pop(rbx);
            a.ret();
            a.Label(ref poll);
            a.mov(rax, __qword_ptr[rbx + WorkOffset]);
            a.ret();
            return [wait, work];
        });
        Assert.True(IdleWaitHooks.TryInstall(new IdleLoop(20, [calls[0]], [calls[1]]), IdleWaitHooks.SingleWaiter));
        Assert.All(calls, call => Assert.True(StubOf(call) < call));
        var threadId = 0;
        var entry = (nint)code;
        var spinner = new Thread(() =>
        {
            Volatile.Write(ref threadId, unchecked((int)DirectExecutionPlatform.Current.CurrentThreadId));
            _caller.Call(entry);
        });
        spinner.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
            using var handle = DirectExecutionBackend.OpenThreadForContext((uint)threadId);
            Assert.NotNull(handle);
            var thread = new IdleThreadMonitor.GuestThread(threadId, 0, 0, 0, "test spinner");
            IReadOnlyList<(ulong, ulong)> ranges = [((ulong)code, _codeEnd)];
            var monitor = new IdleThreadMonitor(() => [thread], () => ranges, uint.MaxValue);
            // Its first round attaches the thread to the stubs, once.
            Assert.True(
                SpinWait.SpinUntil(() => IdleWaitHooks.IsInUse && monitor.FindLoop(thread, handle, out _) is not null, 5000),
                "the loop was never seen");
            var refused = new Dictionary<string, int>();
            var seen = 0;
            for (var look = 0; look < looks; look++)
            {
                var loop = monitor.FindLoop(thread, handle, out var reason);
                if (loop is not null)
                {
                    Assert.Contains(calls[0], loop.WaitCalls);
                    Assert.Contains(calls[1], loop.RoundCalls);
                    seen++;
                }
                else
                {
                    refused[reason] = refused.GetValueOrDefault(reason) + 1;
                }
            }

            // A thread that the host has not run for a while does not answer.
            refused.Remove(IdleThreadMonitor.NoRegisters);
            Assert.Empty(refused);
            Assert.InRange(seen, looks / 2, looks);
        }
        finally
        {
            Volatile.Write(ref *(int*)(_data + stopOffset), 1);
            spinner.Join();
            HostMemory.Free(code, 0, HostMemory.MEM_RELEASE);
        }

        static ulong StubOf(ulong call) => call + 5 + (ulong)(long)*(int*)(call + 1);
    }

    // The whole way: a thread that polls for work takes up a core, is found, proven to wait and put to sleep, and still
    // does every piece of work it is given.
    [GuestExecutionFact]
    public Task TheMonitorPutsAPollingThreadToSleepAndItStillTakesWork() => BlockedWindowExecutionTests.WithFaultHandler(
        typeof(IdleLoopTests), nameof(TheMonitorPutsAPollingThreadToSleepAndItStillTakesWork), () => PutAPollingThreadToSleep(false));

    // The same with a microsecond on the clock between two looks.
    [GuestExecutionFact]
    public Task AThreadThatPausesOnTheClockIsPutToSleepToo() => BlockedWindowExecutionTests.WithFaultHandler(
        typeof(IdleLoopTests), nameof(AThreadThatPausesOnTheClockIsPutToSleepToo), () => PutAPollingThreadToSleep(false, pauseMicroseconds: 1));

    // A title's main loop waits for the GPU this way: no call, and 50 us on the clock between two looks.
    [GuestExecutionFact]
    public Task AThreadThatWaitsWithoutACallIsPutToSleepToo() => !DirectExecutionBackend.TranslatesGuestCode
        ? Task.CompletedTask
        : BlockedWindowExecutionTests.WithFaultHandler(typeof(IdleLoopTests), nameof(AThreadThatWaitsWithoutACallIsPutToSleepToo),
            () => PutAPollingThreadToSleep(false, pauseMicroseconds: 50, calls: false));

    // After a while the wait makes one more call in every round, which looked like work when the loop was found.
    [GuestExecutionFact]
    public Task AThreadWhoseWaitChangesItsRoundSleepsAgain() => BlockedWindowExecutionTests.WithFaultHandler(
        typeof(IdleLoopTests), nameof(AThreadWhoseWaitChangesItsRoundSleepsAgain), () => PutAPollingThreadToSleep(true));

    private void PutAPollingThreadToSleep(bool changesItsRound, uint pauseMicroseconds = 0, bool calls = true)
    {
        Assert.True(IdleWaitHooks.IsSupported);
        const int stopOffset = 32;
        const int lateOffset = 40;
        const int slowestAnswerMilliseconds = 2000;
        var code = Assemble(a =>
        {
            var again = a.CreateLabel();
            var idle = a.CreateLabel();
            var next = a.CreateLabel();
            var poll = a.CreateLabel();
            var check = a.CreateLabel();
            var count = a.CreateLabel();
            var wait = a.CreateLabel();
            a.push(rbx);
            a.mov(rbx, (ulong)_data);
            a.Label(ref again);
            a.nop();
            a.Label(ref wait);
            if (calls)
            {
                a.call(poll);
            }
            else
            {
                a.xor(eax, eax);
                a.cmp(__qword_ptr[rbx + WorkOffset], 0);
                a.setg(al);
            }

            a.test(al, al);
            a.je(idle);
            a.@lock.dec(__qword_ptr[rbx + WorkOffset]);
            a.@lock.inc(__qword_ptr[rbx + DoneOffset]);
            a.jmp(next);
            a.Label(ref idle);
            if (pauseMicroseconds != 0) EmitPause(a, pauseMicroseconds * IdleWaitHooks.CounterFrequency / 1_000_000, looksAtMemoryMeanwhile: false);
            if (calls)
            {
                a.cmp(__dword_ptr[rbx + lateOffset], 0);
                a.je(next);
                a.call(check);
            }

            a.Label(ref next);
            a.cmp(__dword_ptr[rbx + stopOffset], 0);
            a.je(again);
            a.pop(rbx);
            a.ret();
            a.Label(ref check);
            a.mov(ecx, 4000);
            a.Label(ref count);
            a.dec(ecx);
            a.jne(count);
            a.ret();
            a.Label(ref poll);
            a.xor(eax, eax);
            a.cmp(__qword_ptr[rbx + WorkOffset], 0);
            a.setg(al);
            a.ret();
            return [wait];
        });
        var threadId = 0;
        var entry = (nint)_code;
        var worker = new Thread(() =>
        {
            Volatile.Write(ref threadId, unchecked((int)DirectExecutionPlatform.Current.CurrentThreadId));
            _caller.Call(entry);
        });
        worker.Start();
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
        IReadOnlyList<(ulong, ulong)> ranges = [((ulong)_code, _codeEnd)];
        IReadOnlyList<IdleThreadMonitor.GuestThread> threads = [new(threadId, 0, 0, 0, "test poller")];
        var monitor = new IdleThreadMonitor(() => threads, () => ranges, uint.MaxValue)
        {
            // Next to other suites the thread gets much less than a core.
            SuspiciousShare = 0.01,
            LongestBackoffPeriods = 5,
        };
        using var handle = DirectExecutionBackend.OpenThreadForContext((uint)threadId);
        Func<long> countSleeps = calls ? IdleWaitHooks.CountSleeps : IdleClockWaits.CountSleeps;
        try
        {
            Assert.NotNull(handle);
            monitor.Start();
            var sleeps = countSleeps();
            Assert.True(SpinWait.SpinUntil(() => countSleeps() - sleeps > 100, 20_000), "the thread never slept");
            Assert.InRange(MeasureShare(handle), 0, 0.5);

            if (changesItsRound)
            {
                Volatile.Write(ref *(int*)(_data + lateOffset), 1);
                Thread.Sleep(20);
                sleeps = IdleWaitHooks.CountSleeps();
                Assert.True(SpinWait.SpinUntil(() => IdleWaitHooks.CountSleeps() - sleeps > 100, 20_000), "the thread never slept in its longer round");
                Assert.InRange(MeasureShare(handle), 0, 0.5);
            }

            for (var piece = 1; piece <= 50; piece++)
            {
                Interlocked.Increment(ref *(long*)(_data + WorkOffset));
                Assert.True(
                    SpinWait.SpinUntil(() => Volatile.Read(ref *(long*)(_data + DoneOffset)) == piece, slowestAnswerMilliseconds),
                    $"piece {piece} was not taken");
                if (piece % 10 == 0) Thread.Sleep(20);
            }

            Assert.Equal(0, *(long*)(_data + WorkOffset));
        }
        finally
        {
            monitor.Stop();
            Volatile.Write(ref *(int*)(_data + stopOffset), 1);
            worker.Join();
        }

        static double MeasureShare(DirectExecutionBackend.HostThreadHandle thread)
        {
            Assert.True(DirectExecutionBackend.TryReadThreadCycles(thread, out var first));
            var started = Stopwatch.GetTimestamp();
            Thread.Sleep(400);
            Assert.True(DirectExecutionBackend.TryReadThreadCycles(thread, out var last));
            return (last - first) / (Stopwatch.GetElapsedTime(started).TotalSeconds * KernelRuntimeCompatExports.HostTscFrequency);
        }
    }

    // A main loop waits for its jobs, then for the GPU. The second wait is found soon after the first was put to sleep, not after
    // the ten seconds a thread that works is left alone for.
    [GuestExecutionFact]
    public Task AThreadWithTwoWaitsIsSoonAsleepInBoth() => BlockedWindowExecutionTests.WithFaultHandler(
        typeof(IdleLoopTests), nameof(AThreadWithTwoWaitsIsSoonAsleepInBoth), PutAThreadWithTwoWaitsToSleep);

    private void PutAThreadWithTwoWaitsToSleep()
    {
        Assert.True(IdleWaitHooks.IsSupported);
        const int stopOffset = 32;
        const int secondOffset = WorkOffset + 8;
        var calls = Assemble(a =>
        {
            var first = a.CreateLabel();
            var second = a.CreateLabel();
            var pollFirst = a.CreateLabel();
            var pollSecond = a.CreateLabel();
            a.push(rbx);
            a.mov(rbx, (ulong)_data);
            a.nop();
            a.Label(ref first);
            a.call(pollFirst);
            a.test(al, al);
            a.je(first);
            a.nop(8);
            a.Label(ref second);
            a.call(pollSecond);
            a.test(al, al);
            a.je(second);
            a.cmp(__dword_ptr[rbx + stopOffset], 0);
            a.je(first);
            a.pop(rbx);
            a.ret();
            foreach (var (label, offset) in new[] { (pollFirst, WorkOffset), (pollSecond, secondOffset) })
            {
                var poll = label;
                a.Label(ref poll);
                a.cmp(__qword_ptr[rbx + offset], 0);
                a.setne(al);
                a.ret();
            }

            return [first, second];
        });
        var threadId = 0;
        var entry = (nint)_code;
        *(long*)(_data + secondOffset) = 1;
        var worker = new Thread(() =>
        {
            Volatile.Write(ref threadId, unchecked((int)DirectExecutionPlatform.Current.CurrentThreadId));
            _caller.Call(entry);
        });
        worker.Start();
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
        IReadOnlyList<(ulong, ulong)> ranges = [((ulong)_code, _codeEnd)];
        IReadOnlyList<IdleThreadMonitor.GuestThread> threads = [new(threadId, 0, 0, 0, "two waits")];
        // Next to other suites the thread gets much less than a core.
        var monitor = new IdleThreadMonitor(() => threads, () => ranges, uint.MaxValue) { SuspiciousShare = 0.01 };
        try
        {
            monitor.Start();
            Assert.True(SpinWait.SpinUntil(() => IdleWaitHooks.CountSleepers(calls[0]) != 0, 20_000), "it never slept in the first wait");
            Volatile.Write(ref *(long*)(_data + secondOffset), 0);
            Volatile.Write(ref *(long*)(_data + WorkOffset), 1);
            Assert.True(SpinWait.SpinUntil(() => IdleWaitHooks.CountSleepers(calls[1]) != 0, 5_000), "it did not soon sleep in the second wait");
        }
        finally
        {
            monitor.Stop();
            Volatile.Write(ref *(int*)(_data + stopOffset), 1);
            Volatile.Write(ref *(long*)(_data + WorkOffset), 1);
            Volatile.Write(ref *(long*)(_data + secondOffset), 1);
            worker.Join();
        }
    }

    // The code of one wait call changes under threads that run it all the time. The displacements of its two targets differ
    // in every byte, and each address that a mix of the two would call answers with a wrong number.
    [GuestExecutionFact]
    public Task ACallChangesItsTargetUnderRunningThreads() => BlockedWindowExecutionTests.WithFaultHandler(
        typeof(IdleLoopTests), nameof(ACallChangesItsTargetUnderRunningThreads), ChangeACallUnderRunningThreads);

    private void ChangeACallUnderRunningThreads()
    {
        const int stopOffset = 32;
        const int wrongOffset = 40;
        const int changes = 2000;
        const uint near = 0x0000_0840, far = 0x0102_0330;
        const uint landings = 0x0000_1000;
        const uint regionBytes = 0x0104_0000;
        var region = (byte*)HostMemory.Alloc(null, regionBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
        Assert.True(region != null);
        Put(0, a =>
        {
            var again = a.CreateLabel();
            var wrong = a.CreateLabel();
            a.mov(r9, (ulong)_data);
            a.Label(ref again);
            a.xor(eax, eax);
            a.mov(r11, rsp);
            a.nop(5); // the call, put in below
            a.dec(eax);
            a.cmp(eax, 1);
            a.ja(wrong);
            a.cmp(r11, rsp);
            a.jne(wrong);
            a.cmp(__dword_ptr[r9 + stopOffset], 0);
            a.je(again);
            a.ret();
            a.Label(ref wrong);
            a.@lock.inc(__qword_ptr[r9 + wrongOffset]);
            a.mov(rsp, r11);
            a.cmp(__dword_ptr[r9 + stopOffset], 0);
            a.je(again);
            a.ret();
        });
        var place = new ReadOnlySpan<byte>(region, 64).IndexOf((ReadOnlySpan<byte>)[0x0F, 0x1F, 0x44, 0x00, 0x00]);
        Assert.True(place > 0);
        var call = (ulong)region + (ulong)place;
        // The displacement in one cache line, as IdleLoopProver.CanRedirect wants it.
        Assert.Equal((call + 1) / 64, (call + 4) / 64);
        var next = call + 5;
        for (var mix = 0; mix < 16; mix++)
        {
            var displacement = 0u;
            for (var index = 0; index < 4; index++) displacement |= ((mix >> index & 1) == 0 ? near : far) & (0xFFu << (index * 8));
            var answer = mix switch { 0 => 1, 15 => 2, _ => 99 };
            Put(next + displacement - (ulong)region, a =>
            {
                a.mov(eax, answer);
                a.ret();
            });
        }

        ulong[] targets = [next + near, next + far];
        ulong[] landing = [(ulong)region + landings, (ulong)region + landings + 64];
        for (var index = 0; index < targets.Length; index++)
        {
            var push = IdleWaitHooks.AssembleLanding(next);
            var target = targets[index];
            push.CopyTo(new Span<byte>((void*)landing[index], push.Length));
            Put(landing[index] + (ulong)push.Length - (ulong)region, a => a.jmp(target));
        }

        *(uint*)(call + 1) = near;
        *(byte*)call = 0xE8;
        var entry = (nint)region;
        var threads = Enumerable.Range(0, 3).Select(_ => new Thread(() => _caller.Call(entry))).ToArray();
        foreach (var thread in threads) thread.Start();
        try
        {
            for (var change = 0; change < changes; change++)
            {
                var (from, to) = (change % 2, 1 - change % 2);
                Assert.True(DirectExecutionBackend.TryRedirectCall(call, targets[from], targets[to], landing[to]));
                Assert.False(DirectExecutionBackend.TryRedirectCall(call, targets[from], targets[to], landing[to]));
            }
        }
        finally
        {
            Volatile.Write(ref *(int*)(_data + stopOffset), 1);
            foreach (var thread in threads) thread.Join();
        }

        Assert.Equal(0, *(long*)(_data + wrongOffset));
        HostMemory.Free(region, 0, HostMemory.MEM_RELEASE);

        void Put(ulong offset, Action<Assembler> emit)
        {
            var a = new Assembler(64);
            emit(a);
            using var stream = new MemoryStream();
            a.Assemble(new StreamCodeWriter(stream), (ulong)region + offset);
            stream.ToArray().CopyTo(new Span<byte>(region + offset, (int)stream.Length));
        }
    }

    [GuestExecutionFact]
    public void ALandingLeavesTheStackAndTheFlagsAsACallDoes()
    {
        const ulong returnAddress = 0x1234_5678_9ABC_DEF0;
        var landing = IdleWaitHooks.AssembleLanding(returnAddress);
        var a = new Assembler(64);
        a.stc();
        a.pushfq();
        a.pop(r9);
        a.mov(rdx, rsp);
        a.db(landing);
        a.pushfq();
        a.pop(r10);
        a.pop(rax);
        a.sub(rdx, rsp);
        a.sub(r10, r9);
        a.or(rdx, r10);
        a.mov(r11, (ulong)_data);
        a.mov(__qword_ptr[r11], rdx);
        a.ret();
        using var stream = new MemoryStream();
        a.Assemble(new StreamCodeWriter(stream), (ulong)_code);
        stream.ToArray().CopyTo(new Span<byte>(_code, CodeBytes));
        *(long*)_data = -1;
        Assert.Equal(returnAddress, _caller.Call((nint)_code));
        Assert.Equal(0, *(long*)_data);
    }

    private static ulong Pattern(int index) => 0x9E37_79B9_7F4A_7C15UL * (ulong)(index + 1);

    private ulong[] AssembleRegisterCheck(bool worked)
    {
        var output = (ulong)_data + OutputOffset;
        for (var index = 0; index < 64; index++) ((ulong*)output)[index] = Pattern(100 + index);
        return Assemble(a =>
        {
            var target = a.CreateLabel();
            var work = a.CreateLabel();
            var wait = a.CreateLabel();
            AssemblerRegister64[] preserved = [rbx, rbp, rsi, rdi, r12, r13, r14, r15];
            foreach (var register in preserved) a.push(register);
            a.sub(rsp, 168);
            for (var index = 6; index < 16; index++) a.movups(__xmmword_ptr[rsp + (index - 6) * 16], new AssemblerRegisterXMM(Register.XMM0 + index));
            a.mov(rax, output);
            for (var index = 0; index < 16; index++) a.vmovups(new AssemblerRegisterYMM(Register.YMM0 + index), __ymmword_ptr[rax + index * 32]);
            if (worked) a.Label(ref work);
            if (worked) a.call(target);
            for (var index = 0; index < _checkedRegisters.Length; index++) a.mov(_checkedRegisters[index], Pattern(index));
            a.cmp(al, 0x80);
            a.Label(ref wait);
            a.call(target);
            a.push(rax);
            a.mov(rax, output + ResultOffset);
            for (var index = 1; index < _checkedRegisters.Length; index++) a.mov(__qword_ptr[rax + index * 8], _checkedRegisters[index]);
            a.pop(__qword_ptr[rax]);
            a.lahf();
            a.seto(al);
            a.movzx(ecx, ax);
            a.mov(rax, output + ResultOffset);
            a.mov(__qword_ptr[rax + FlagsOffset], rcx);
            for (var index = 0; index < 16; index++) a.vmovups(__ymmword_ptr[rax + 256 + index * 32], new AssemblerRegisterYMM(Register.YMM0 + index));
            for (var index = 6; index < 16; index++) a.movups(new AssemblerRegisterXMM(Register.XMM0 + index), __xmmword_ptr[rsp + (index - 6) * 16]);
            a.vzeroupper();
            a.add(rsp, 168);
            foreach (var register in preserved.Reverse()) a.pop(register);
            a.ret();
            a.Label(ref target);
            a.nop();
            a.ret();
            return worked ? [work, wait] : [wait];
        });
    }

    // As a compiler writes "wait until the clock has moved on by ticks". Uses rax, rcx and rdx.
    private static void EmitPause(Assembler a, ulong ticks, bool looksAtMemoryMeanwhile)
    {
        var watching = a.CreateLabel();
        a.rdtsc();
        a.mov(ecx, eax);
        a.add(rcx, (int)ticks);
        a.shl(rdx, 32);
        a.add(rcx, rdx);
        a.Label(ref watching);
        a.rdtsc();
        a.mov(eax, eax);
        a.shl(rdx, 32);
        a.or(rdx, rax);
        if (looksAtMemoryMeanwhile) a.test(__byte_ptr[rbx + WorkOffset], 1);
        a.cmp(rdx, rcx);
        a.jl(watching);
    }

    private static void PollUnderLock(Assembler a)
    {
        a.mov(ecx, 1);
        a.xchg(__qword_ptr[rbx + LockOffset], rcx);
        a.cmp(__qword_ptr[rbx + WorkOffset], 0);
        a.setne(al);
        a.mov(__qword_ptr[rbx + LockOffset], 0);
        a.ret();
    }

    private static void ReadWork(Assembler a)
    {
        a.mov(rdx, __qword_ptr[rbx + WorkOffset]);
        a.ret();
    }

    private IdleLoop? Prove(
        Action<Assembler, Label, Label> emitLoop, Action<Assembler> emitPoll, out (ulong Start, ulong Second) labels, out string reason,
        bool clockReads = false)
    {
        var addresses = Assemble(a =>
        {
            var start = a.CreateLabel();
            var poll = a.CreateLabel();
            var work = a.CreateLabel();
            a.Label(ref start);
            a.nop();
            emitLoop(a, poll, work);
            a.int3();
            a.Label(ref poll);
            emitPoll(a);
            a.Label(ref work);
            a.nop();
            a.ret();
            return [start, work];
        });
        var loop = IdleLoopProver.Prove(CreateMachine(addresses[0]), (ulong)_stack, (ulong)_stack + StackBytes, out reason, clockReads);
        labels = (addresses[0] + 1, FindCallTo(addresses[1]));
        return loop;
    }

    private GuestCodeInterpreter CreateMachine(ulong instructionPointer)
    {
        var state = new GuestMachineState { InstructionPointer = instructionPointer };
        state.Registers[3] = (ulong)_data;
        state.Registers[4] = (ulong)_stack + StackBytes / 2;
        state.Registers[13] = 1;
        return new GuestCodeInterpreter(
            state, DirectExecutionBackend.TryReadGuestBytes, address => address >= (ulong)_code && address < _codeEnd,
            static target => target, 0, 0, 12345, ShortPauseTicks);
    }

    private ulong FindCallTo(ulong target)
    {
        var decoder = Decoder.Create(64, new ReadOnlySpan<byte>(_code, CodeBytes).ToArray(), (ulong)_code);
        while (decoder.IP < _codeEnd)
        {
            var instruction = decoder.Decode();
            if (instruction.Code == Code.Call_rel32_64 && instruction.NearBranchTarget == target) return instruction.IP;
        }

        return 0;
    }

    private ulong[] Assemble(Func<Assembler, Label[]> emit) => AssembleAt(_code, emit);

    private ulong[] AssembleAt(byte* code, Func<Assembler, Label[]> emit)
    {
        var a = new Assembler(64);
        var labels = emit(a);
        using var stream = new MemoryStream();
        var result = a.Assemble(new StreamCodeWriter(stream), (ulong)code, BlockEncoderOptions.ReturnNewInstructionOffsets);
        stream.ToArray().CopyTo(new Span<byte>(code, CodeBytes));
        _codeEnd = (ulong)code + (ulong)stream.Length;
        return labels.Select(label => result.GetLabelRIP(label)).ToArray();
    }
}
