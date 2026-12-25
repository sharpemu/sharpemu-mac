// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Tests.Shared;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed unsafe class IdleLoopTests : IDisposable
{
    private const int CodeBytes = 4096;
    private const int DataBytes = 4096;
    private const int StackBytes = 8192;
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
    private ulong _codeEnd;

    public IdleLoopTests()
    {
        _code = (byte*)HostMemory.Alloc(null, CodeBytes + DataBytes + StackBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
        _data = _code + CodeBytes;
        _stack = _data + DataBytes;
    }

    public void Dispose() => HostMemory.Free(_code, 0, HostMemory.MEM_RELEASE);

    [NativeX64Fact]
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

    [NativeX64Fact]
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

    [NativeX64Fact]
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

    [NativeX64Fact]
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

    [NativeX64Fact]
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

    [NativeX64Fact]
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

    [NativeX64Theory]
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

    [NativeX64Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WaitingKeepsEveryRegister(bool worked)
    {
        Assert.True(IdleWaitHooks.IsSupported);
        var calls = AssembleRegisterCheck(worked);
        var result = (ulong)_data + OutputOffset + ResultOffset;
        var run = (delegate* unmanaged<void>)_code;
        run();
        var expected = new Span<byte>((void*)result, ResultBytes).ToArray();
        Assert.True(IdleWaitHooks.TryInstall(new IdleLoop(1_000_000, [calls[^1]], calls[..^1]), new IdleWaitHooks.Policy(0, 0, 1, 100, 100)));
        var before = IdleWaitHooks.CountSleeps();
        for (var round = 0; round < 20; round++)
        {
            new Span<byte>((void*)result, ResultBytes).Clear();
            run();
            Assert.Equal(expected, new Span<byte>((void*)result, ResultBytes).ToArray());
        }

        var sleeps = IdleWaitHooks.CountSleeps() - before;
        if (worked) Assert.Equal(0, sleeps);
        else Assert.InRange(sleeps, 1, 19);
    }

    [NativeX64Fact]
    public void ASleepingThreadShowsItsRegistersAndCanBeKeptAwake()
    {
        Assert.True(IdleWaitHooks.IsSupported);
        var call = AssembleRegisterCheck(false)[0];
        var code = (nint)_code;
        ((delegate* unmanaged<void>)code)();
        var savedFlags = *(uint*)(_data + OutputOffset + ResultOffset + FlagsOffset);
        Assert.True(IdleWaitHooks.TryInstall(new IdleLoop(1_000_000, [call], []), new IdleWaitHooks.Policy(0, 0, 1, 5000, 5000)));
        var stopping = false;
        var rounds = 0;
        var thread = new Thread(() =>
        {
            while (!Volatile.Read(ref stopping))
            {
                GcSafePoint.Poll();
                ((delegate* unmanaged<void>)code)();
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

    // The whole way: a thread that polls for work takes up a core, is found, proven to wait and put to sleep, and still
    // does every piece of work it is given.
    [NativeX64Fact]
    public void TheMonitorPutsAPollingThreadToSleepAndItStillTakesWork()
    {
        Assert.True(IdleWaitHooks.IsSupported);
        const int stopOffset = 32;
        const int slowestAnswerMilliseconds = 2000;
        var code = Assemble(a =>
        {
            var again = a.CreateLabel();
            var idle = a.CreateLabel();
            var poll = a.CreateLabel();
            var wait = a.CreateLabel();
            a.push(rbx);
            a.mov(rbx, (ulong)_data);
            a.Label(ref again);
            a.nop();
            a.Label(ref wait);
            a.call(poll);
            a.test(al, al);
            a.je(idle);
            a.@lock.dec(__qword_ptr[rbx + WorkOffset]);
            a.@lock.inc(__qword_ptr[rbx + DoneOffset]);
            a.Label(ref idle);
            a.cmp(__dword_ptr[rbx + stopOffset], 0);
            a.je(again);
            a.pop(rbx);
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
            ((delegate* unmanaged<void>)entry)();
        });
        worker.Start();
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
        IReadOnlyList<(ulong, ulong)> ranges = [((ulong)_code, _codeEnd)];
        IReadOnlyList<IdleThreadMonitor.GuestThread> threads = [new(threadId, 0, 0, 0, "test poller")];
        var changes = 0;
        var monitor = new IdleThreadMonitor(() => threads, () => ranges, uint.MaxValue, (_, change) =>
        {
            changes++;
            change!();
        })
        {
            // Next to other suites the thread gets much less than a core.
            SuspiciousShare = 0.01,
        };
        using var handle = DirectExecutionBackend.OpenThreadForContext((uint)threadId);
        try
        {
            Assert.NotNull(handle);
            monitor.Start();
            var sleeps = IdleWaitHooks.CountSleeps();
            Assert.True(SpinWait.SpinUntil(() => IdleWaitHooks.CountSleeps() - sleeps > 100, 20_000), "the thread never slept");
            Assert.Equal(1, changes);
            Assert.InRange(MeasureShare(handle), 0, 0.5);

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

    // The code of one wait call changes under threads that run it all the time.
    [NativeX64Fact]
    public void ACallChangesItsTargetUnderRunningThreads()
    {
        const int stopOffset = 32;
        const int wrongOffset = 40;
        var labels = Assemble(a =>
        {
            var again = a.CreateLabel();
            var right = a.CreateLabel();
            var call = a.CreateLabel();
            var one = a.CreateLabel();
            var two = a.CreateLabel();
            a.mov(r9, (ulong)_data);
            a.Label(ref again);
            a.xor(eax, eax);
            a.Label(ref call);
            a.call(one);
            a.dec(eax);
            a.cmp(eax, 1);
            a.jbe(right);
            a.@lock.inc(__qword_ptr[r9 + wrongOffset]);
            a.Label(ref right);
            a.cmp(__dword_ptr[r9 + stopOffset], 0);
            a.je(again);
            a.ret();
            a.Label(ref one);
            a.mov(eax, 1);
            a.ret();
            a.Label(ref two);
            a.mov(eax, 2);
            a.ret();
            return [call, one, two];
        });
        var entry = (nint)_code;
        var threads = Enumerable.Range(0, 3).Select(_ => new Thread(() => ((delegate* unmanaged<void>)entry)())).ToArray();
        foreach (var thread in threads) thread.Start();
        try
        {
            for (var change = 0; change < 500; change++)
            {
                var (from, to) = change % 2 == 0 ? (labels[1], labels[2]) : (labels[2], labels[1]);
                Assert.True(DirectExecutionBackend.TryRedirectCall(labels[0], from, to, null));
                Assert.False(DirectExecutionBackend.TryRedirectCall(labels[0], from, to, null));
            }
        }
        finally
        {
            Volatile.Write(ref *(int*)(_data + stopOffset), 1);
            foreach (var thread in threads) thread.Join();
        }

        Assert.Equal(0, *(long*)(_data + wrongOffset));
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
        Action<Assembler, Label, Label> emitLoop, Action<Assembler> emitPoll, out (ulong Start, ulong Second) labels, out string reason)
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
        var loop = IdleLoopProver.Prove(CreateMachine(addresses[0]), (ulong)_stack, (ulong)_stack + StackBytes, out reason);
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
            static target => target, 0, 0, 12345);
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

    private ulong[] Assemble(Func<Assembler, Label[]> emit)
    {
        var a = new Assembler(64);
        var labels = emit(a);
        using var stream = new MemoryStream();
        var result = a.Assemble(new StreamCodeWriter(stream), (ulong)_code, BlockEncoderOptions.ReturnNewInstructionOffsets);
        stream.ToArray().CopyTo(new Span<byte>(_code, CodeBytes));
        _codeEnd = (ulong)_code + (ulong)stream.Length;
        return labels.Select(label => result.GetLabelRIP(label)).ToArray();
    }
}
