// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed unsafe class RunningThreadCaptureTests : IDisposable
{
    private const int CodeBytes = 4096;
    private const int StopOffset = 2048;
    private const int Captures = 3000;

    // Each step of the loop is followed by a compare with memory and a branch.
    private const int InstructionsPerStep = 3;

    // A register that holds Factor * n once the instruction at Index has run in the n-th round.
    private readonly record struct Step(int Index, int Factor, Func<GuestMachineState, ulong> Read);

    private static readonly Step[] _steps =
    [
        new(0 * InstructionsPerStep, 1, static state => state.Registers[0]),
        new(1 * InstructionsPerStep, 3, static state => state.Registers[1]),
        new(2 * InstructionsPerStep, 4, static state => state.Registers[2]),
        new(3 * InstructionsPerStep, 4, static state => state.Vectors[3 * GuestMachineState.LanesPerVector]),
        new(4 * InstructionsPerStep, 5, static state => state.Registers[8]),
        new(5 * InstructionsPerStep, 6, static state => state.Registers[9]),
        new(6 * InstructionsPerStep, 6, static state => state.Vectors[5 * GuestMachineState.LanesPerVector]),
        new(7 * InstructionsPerStep, 7, static state => state.Registers[11]),
    ];

    private readonly byte* _code = (byte*)HostMemory.Alloc(
        null, CodeBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);

    private readonly EmittedCodeCaller _caller = new();

    public void Dispose()
    {
        _caller.Dispose();
        HostMemory.Free(_code, 0, HostMemory.MEM_RELEASE);
    }

    [GuestExecutionFact]
    public void ACaptureIsTheStateBetweenTwoInstructions()
    {
        var instructions = AssembleCounter();
        var threadId = 0;
        var worker = StartWorker(() => _caller.Call((nint)_code), id => Volatile.Write(ref threadId, id));
        try
        {
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
            using var handle = DirectExecutionBackend.OpenThreadForContext((uint)threadId);
            Assert.NotNull(handle);
            // Translated code answers only once the thread is in it, which on a busy machine can be long after its id is known.
            Assert.True(SpinWait.SpinUntil(() => DirectExecutionBackend.TryCaptureGuestState(handle, new GuestMachineState()), 30_000));
            var seen = new int[instructions.Length];
            var last = 0UL;
            var unanswered = 0;
            for (var capture = 0; capture < Captures; capture++)
            {
                // A thread that gets no core in time does not answer; the next request must find it all the same.
                var state = new GuestMachineState();
                if (!DirectExecutionBackend.TryCaptureGuestState(handle, state))
                {
                    Assert.True(++unanswered <= Captures / 20, $"capture {capture} is the {unanswered}th without an answer");
                    continue;
                }

                var position = Array.IndexOf(instructions, state.InstructionPointer);
                if (position < 0)
                {
                    // Before the loop is entered, in code of the runtime.
                    Assert.False(state.InstructionPointer > instructions[0] && state.InstructionPointer < (ulong)_code + CodeBytes,
                        $"0x{state.InstructionPointer:X} is inside an instruction");
                    continue;
                }

                seen[position]++;
                var round = state.Registers[0] + (position == 0 ? 1u : 0u);
                foreach (var step in _steps)
                {
                    var expected = (ulong)step.Factor * (step.Index < position ? round : round - 1);
                    Assert.True(expected == step.Read(state),
                        $"capture {capture} at instruction {position}: the result of {step.Index} is {step.Read(state)}, not {expected}");
                }

                Assert.True(round >= last, "the thread ran backwards");
                last = round;
            }

            // Captures that never leave one instruction would prove nothing. Translated code answers where the loop begins.
            Assert.True(seen.Count(static count => count != 0) >= (GuestExecution.IsTranslated ? 1 : 3), string.Join(',', seen));
        }
        finally
        {
            *(int*)(_code + StopOffset) = 1;
            worker.Join();
        }
    }

    [NativeX64Fact]
    public void AThreadThatSleepsAnswersAndOneThatEndedDoesNot()
    {
        var threadId = 0;
        using var leave = new ManualResetEventSlim();
        var worker = StartWorker(leave.Wait, id => Volatile.Write(ref threadId, id));
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
        using var handle = DirectExecutionBackend.OpenThreadForContext((uint)threadId);
        Assert.NotNull(handle);
        Assert.Equal((uint)threadId, DirectExecutionPlatform.Current.GetThreadId(handle.DangerousGetHandle()));
        Thread.Sleep(50);
        for (var capture = 0; capture < 20; capture++)
        {
            Assert.True(SpinWait.SpinUntil(() => DirectExecutionBackend.TryCaptureGuestState(handle, new GuestMachineState()), 5000));
        }

        Assert.False(worker.Join(50), "a capture ended the thread's wait");
        leave.Set();
        worker.Join();
        Assert.True(SpinWait.SpinUntil(() => !DirectExecutionBackend.TryReadThreadCycles(handle, out _), 5000));
        Assert.False(DirectExecutionBackend.TryCaptureGuestState(handle, new GuestMachineState()));
        Assert.Null(DirectExecutionBackend.OpenThreadForContext((uint)threadId));

        // The request that found nobody is over.
        ACaptureIsTheStateBetweenTwoInstructions();
    }

    // The answer of a thread that lost its core while it copied comes after the request was given up.
    [NativeX64Fact]
    public void AnAnswerThatComesTooLateDoesNotEndTheCaptures()
    {
        if (!OperatingSystem.IsMacOS()) return;
        const int copied = 3;
        AThreadThatSleepsAnswersAndOneThatEndedDoesNot();
        var capture = DirectExecutionPlatform.Current.GetType().Assembly
            .GetType("SharpEmu.Cpu.DirectExecution.MacOS.X64.MacOSThreadCapture", throwOnError: true)!;
        var request = capture.GetField("_request", BindingFlags.NonPublic | BindingFlags.Static)!.GetValue(null)!;
        Volatile.Write(ref *(int*)Pointer.Unbox(request), copied);
        AThreadThatSleepsAnswersAndOneThatEndedDoesNot();
    }

    [GuestExecutionFact]
    public void TheCensusSeesWhereAThreadRuns()
    {
        AssembleCounter();
        var threadId = 0;
        var worker = StartWorker(() => _caller.Call((nint)_code), id => Volatile.Write(ref threadId, id));
        try
        {
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref threadId) != 0, 5000));
            Assert.True(SpinWait.SpinUntil(
                () => DirectExecutionBackend.TryCaptureCensusRegisters((uint)threadId, out var registers) &&
                    registers.Rip >= (ulong)_code && registers.Rip < (ulong)_code + CodeBytes,
                5000));
        }
        finally
        {
            *(int*)(_code + StopOffset) = 1;
            worker.Join();
        }
    }

    [GuestExecutionFact]
    public void OnlyTheThreadThatRunsUsesCycles()
    {
        int busyId = 0, idleId = 0, stop = 0;
        var busy = StartWorker(() => { while (Volatile.Read(ref stop) == 0) Thread.SpinWait(100); }, id => Volatile.Write(ref busyId, id));
        var idle = StartWorker(() => { while (Volatile.Read(ref stop) == 0) Thread.Sleep(20); }, id => Volatile.Write(ref idleId, id));
        try
        {
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref busyId) != 0 && Volatile.Read(ref idleId) != 0, 5000));
            using var busyHandle = DirectExecutionBackend.OpenThreadForContext((uint)busyId);
            using var idleHandle = DirectExecutionBackend.OpenThreadForContext((uint)idleId);
            Assert.True(DirectExecutionBackend.TryReadThreadCycles(busyHandle!, out var busyBefore));
            Assert.True(DirectExecutionBackend.TryReadThreadCycles(idleHandle!, out var idleBefore));
            Thread.Sleep(500);
            Assert.True(DirectExecutionBackend.TryReadThreadCycles(busyHandle!, out var busyAfter));
            Assert.True(DirectExecutionBackend.TryReadThreadCycles(idleHandle!, out var idleAfter));

            // A machine under load gives a busy thread less than a core, never more.
            var busyShare = (double)(busyAfter - busyBefore) / KernelRuntimeCompatExports.HostTscFrequency;
            var idleShare = (double)(idleAfter - idleBefore) / KernelRuntimeCompatExports.HostTscFrequency;
            Assert.InRange(busyShare, 0.02, 2);
            Assert.True(idleShare < busyShare / 2, $"idle {idleShare}, busy {busyShare}");
        }
        finally
        {
            Volatile.Write(ref stop, 1);
            busy.Join();
            idle.Join();
        }
    }

    private static Thread StartWorker(Action body, Action<int> publishId)
    {
        var worker = new Thread(() =>
        {
            publishId(unchecked((int)DirectExecutionPlatform.Current.CurrentThreadId));
            body();
        });
        worker.Start();
        return worker;
    }

    // Every instruction of the loop, from its first.
    private ulong[] AssembleCounter()
    {
        *(int*)(_code + StopOffset) = 0;
        var a = new Assembler(64);
        var again = a.CreateLabel();
        var leave = a.CreateLabel();
        a.xor(eax, eax);
        a.xor(ecx, ecx);
        a.xor(edx, edx);
        a.pxor(xmm3, xmm3);
        a.pxor(xmm5, xmm5);
        a.xor(r8d, r8d);
        a.xor(r9d, r9d);
        a.xor(r11d, r11d);
        a.mov(r10, (ulong)(_code + StopOffset));
        a.Label(ref again);
        Action[] steps =
        [
            () => a.inc(rax),
            () => a.lea(rcx, __[rax + rax * 2]),
            () => a.lea(rdx, __[rcx + rax]),
            () => a.movq(xmm3, rdx),
            () => a.lea(r8, __[rdx + rax]),
            () => a.lea(r9, __[r8 + rax]),
            () => a.movq(xmm5, r9),
            () => a.lea(r11, __[r9 + rax]),
        ];
        foreach (var step in steps)
        {
            // A signal finds the thread at an instruction that waits for memory far more often than at any other, on some
            // hosts at nothing else: one after every step has it find the thread after each of them.
            step();
            a.cmp(__dword_ptr[r10], 0);
            a.jne(leave);
        }

        a.jmp(again);
        a.Label(ref leave);
        a.ret();
        using var stream = new MemoryStream();
        var result = a.Assemble(new StreamCodeWriter(stream), (ulong)_code, BlockEncoderOptions.ReturnNewInstructionOffsets);
        stream.ToArray().CopyTo(new Span<byte>(_code, StopOffset));
        var decoder = Decoder.Create(64, stream.ToArray(), (ulong)_code);
        var addresses = new List<ulong>();
        while (decoder.IP < (ulong)_code + (ulong)stream.Length)
        {
            var instruction = decoder.Decode();
            if (instruction.IP >= result.GetLabelRIP(again) && instruction.Mnemonic != Mnemonic.Ret) addresses.Add(instruction.IP);
        }

        return addresses.ToArray();
    }
}
