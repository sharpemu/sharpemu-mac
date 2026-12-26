// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Direct links between regions and the return stack, with guests that do not return in order.</summary>
public sealed unsafe class CallAndReturnTests
{
    private const ulong StackTop = GuestMemory.Data + 16384 - 64;

    private static readonly (string Name, Action<Assembler> Build, ulong Count)[] Programs =
    [
        ("recursion deeper than the return stack", a =>
        {
            var function = a.CreateLabel();
            var done = a.CreateLabel();
            var end = a.CreateLabel();
            a.call(function);
            a.jmp(end);
            a.Label(ref function);
            a.dec(ecx);
            a.jz(done);
            a.call(function);
            a.Label(ref done);
            a.inc(rax);
            a.ret();
            a.Label(ref end);
            a.nop();
        }, 1500),
        ("unwinding many frames at once, again and again", a =>
        {
            var loop = a.CreateLabel();
            var function = a.CreateLabel();
            var unwind = a.CreateLabel();
            var outer = a.CreateLabel();
            var end = a.CreateLabel();
            a.mov(rbx, rcx);
            a.Label(ref loop);
            a.call(outer);
            a.dec(rbx);
            a.jnz(loop);
            a.jmp(end);
            a.Label(ref outer);
            a.mov(rdi, rsp);
            a.mov(ecx, ebx);
            a.and(ecx, 15);
            a.inc(ecx);
            a.call(function);
            a.add(rax, 1000);
            a.ret();
            a.Label(ref function);
            a.inc(rax);
            a.dec(ecx);
            a.jz(unwind);
            a.call(function);
            a.add(rax, 7);
            a.ret();
            a.Label(ref unwind);
            a.mov(rsp, rdi);
            a.ret();
            a.Label(ref end);
            a.nop();
        }, 200),
        ("returns used as jumps", a =>
        {
            var loop = a.CreateLabel();
            var function = a.CreateLabel();
            var target = a.CreateLabel();
            var end = a.CreateLabel();
            a.Label(ref loop);
            a.call(function);
            a.dec(rcx);
            a.jnz(loop);
            a.jmp(end);
            a.Label(ref function);
            a.lea(rdx, __[target]);
            a.push(rdx);
            a.ret();
            a.inc(rax);
            a.Label(ref target);
            a.add(rax, 3);
            a.ret();
            a.Label(ref end);
            a.nop();
        }, 50),
        ("two stacks taking turns", a =>
        {
            var loop = a.CreateLabel();
            var other = a.CreateLabel();
            var swap = a.CreateLabel();
            var end = a.CreateLabel();
            a.lea(rsi, __qword_ptr[rsp - 4096]);
            a.lea(rdx, __[other]);
            a.mov(__qword_ptr[rsi], rdx);
            a.Label(ref loop);
            a.inc(rax);
            a.call(swap);
            a.dec(rcx);
            a.jnz(loop);
            a.jmp(end);
            a.Label(ref swap);
            a.xchg(rsp, rsi);
            a.ret();
            a.Label(ref other);
            a.add(rax, 100);
            a.call(swap);
            a.jmp(other);
            a.Label(ref end);
            a.xor(edx, edx);
        }, 60),
    ];

    [OracleFact]
    public void UnorderedReturnsMatchRosetta()
    {
        var cases = Programs.Select(p =>
        {
            var before = ControlFlowTests.Start((1, p.Count));
            before.Gpr[4] = StackTop;
            return (ControlFlowTests.Assemble(p.Build), before);
        }).ToList();
        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < cases.Count; n++)
            {
                foreach (var ordering in Enum.GetValues<MemoryOrdering>())
                {
                    var (after, exit) = GuestProgram.Translate(cases[n].Item1, cases[n].before, ordering);
                    Assert.Equal((Programs[n].Name, GuestExit.StopAddress), (Programs[n].Name, exit));
                    Assert.Equal(expected[n].Gpr, after.Gpr);
                }
            }
        }
    }

    /// <summary>
    /// A stop address stands for a function the host runs: it returns for the guest. That must keep the return
    /// stack in step, or every later return would miss.
    /// </summary>
    [NativeFact]
    public void CalleesOfTheHostKeepTheReturnStackInStep()
    {
        const int calls = 100;
        const ulong import = GuestProgram.Import;
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                var function = a.CreateLabel();
                var end = a.CreateLabel();
                a.call(function);
                a.add(rax, 1000);
                a.jmp(end);
                a.Label(ref function);
                for (var n = 0; n < calls; n++)
                {
                    a.call(rbx);
                }

                a.ret();
                a.Label(ref end);
                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = new SoleRunner(
                new GuestCode(GuestMemory.Read, MemoryOrdering.Hardware, GuestProgram.Stops));
            var state = runner.State;
            state->Rip = GuestMemory.Code;
            state->Gpr[4] = StackTop;
            state->Gpr[3] = import;
            var start = state->ReturnStack;
            for (var n = 0; n < calls; n++)
            {
                Assert.Equal(GuestExit.StopAddress, runner.Run());
                Assert.Equal(import, state->Rip);
                Assert.NotEqual(start, state->ReturnStack);
                state->Gpr[0]++;
                state->Rip = *(ulong*)state->Gpr[4];
                state->Gpr[4] += 8;
            }

            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(GuestProgram.Stop, state->Rip);
            Assert.Equal(1000ul + calls, state->Gpr[0]);
            Assert.Equal(start, state->ReturnStack);
        }
    }

    /// <summary>Direct links skip the dispatcher, so a loop made of calls has to check for a request itself.</summary>
    [NativeFact]
    public void AnEndlessLoopOfCallsCanBeStopped()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                var first = a.CreateLabel();
                var second = a.CreateLabel();
                a.call(first);
                a.Label(ref first);
                a.add(rsp, 8);
                a.inc(rax);
                a.mov(__qword_ptr[rdi], rax);
                a.call(second);
                a.nop();
                a.Label(ref second);
                a.add(rsp, 8);
                a.call(first);
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = (nint)runner.State;
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[4] = StackTop;
            runner.State->Gpr[7] = GuestMemory.Data;
            *(ulong*)GuestMemory.Data = 0;
            for (var n = 0; n < 3; n++)
            {
                var before = runner.State->Gpr[0];
                var stopper = new Thread(() =>
                {
                    // Once the loop is on its way, however long the first translation takes.
                    SpinWait.SpinUntil(() => Volatile.Read(ref *(ulong*)GuestMemory.Data) > before + 1000);
                    Volatile.Write(ref ((GuestState*)state)->ExitRequested, 1);
                });
                stopper.Start();
                Assert.Equal(GuestExit.Requested, runner.Run());
                stopper.Join();
                runner.State->ExitRequested = 0;
                Assert.True(runner.State->Gpr[0] > before + 1000);
            }
        }
    }
}
