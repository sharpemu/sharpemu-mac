// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Loops with a pause, in which a guest thread does nothing but wait.</summary>
public sealed unsafe class SpinWaitTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromMilliseconds(5);

    // Longer than the thread can be kept from running between two pauses, or the wait would begin anew.
    private static readonly TimeSpan Gap = TimeSpan.FromSeconds(10);

    /// <summary>Waits until [r15] is not zero, and counts the rounds in rax.</summary>
    private static void Wait(Assembler a)
    {
        var again = a.CreateLabel();
        a.Label(ref again);
        a.inc(rax);
        a.pause();
        a.cmp(__qword_ptr[r15], 0);
        a.je(again);
    }

    private static SoleRunner Start(Action<Assembler> build)
    {
        ControlFlowTests.Assemble(build).CopyTo(GuestMemory.CodeBytes);
        GuestMemory.DataBytes.Clear();
        var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
        runner.State->Rip = GuestMemory.Code;
        runner.State->Gpr[4] = GuestMemory.Data + 4096;
        runner.State->Gpr[15] = GuestMemory.Data;
        return runner;
    }

    /// <summary>A wait ends translated code after the limit and no sooner, again and again, and goes on where it was.</summary>
    [NativeFact]
    public void ALongWaitComesBackEachTimeTheLimitHasPassed()
    {
        lock (GuestMemory.Gate)
        {
            using var runner = Start(Wait);
            runner.LimitSpinning(Limit, Gap);
            var rounds = 0ul;
            var started = Stopwatch.GetTimestamp();
            Assert.Equal(GuestExit.Spinning, runner.Run());
            Assert.True(Stopwatch.GetElapsedTime(started) >= Limit, "the wait was cut short");
            Assert.Equal(GuestMemory.Code + 5, runner.State->Rip);
            Assert.True(runner.State->Gpr[0] > rounds);

            // It has waited for longer than the limit already, so the next pause says so again.
            rounds = runner.State->Gpr[0];
            Assert.Equal(GuestExit.Spinning, runner.Run());
            Assert.Equal(rounds + 1, runner.State->Gpr[0]);

            GuestMemory.DataBytes[0] = 1;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(rounds + 1, runner.State->Gpr[0]);
        }
    }

    /// <summary>A nap lies between two pauses, so the thread then waits awake for as long as before the first one.</summary>
    [NativeFact]
    public void ATimeWithoutAPauseBeginsANewWait()
    {
        lock (GuestMemory.Gate)
        {
            using var runner = Start(Wait);
            runner.LimitSpinning(Limit, TimeSpan.FromMilliseconds(2));
            for (var n = 0; n < 5; n++)
            {
                Assert.Equal(GuestExit.Spinning, runner.Run());
                Thread.Sleep(3);
                var started = Stopwatch.GetTimestamp();
                Assert.Equal(GuestExit.Spinning, runner.Run());
                Assert.True(Stopwatch.GetElapsedTime(started) >= Limit, "the nap counted as part of the wait");
                Thread.Sleep(3);
            }
        }
    }

    /// <summary>A runner is used again for the next guest thread, which must not go on with the wait of the one before.</summary>
    [NativeFact]
    public void AnotherThreadBeginsAnew()
    {
        lock (GuestMemory.Gate)
        {
            using var runner = Start(a =>
            {
                a.std();
                Wait(a);
            });
            runner.LimitSpinning(Limit, Gap);
            Assert.Equal(GuestExit.Spinning, runner.Run());
            Assert.Equal(1ul, runner.State->Direction);
            runner.BeginThread();
            Assert.Equal(0ul, runner.State->Direction);
            var started = Stopwatch.GetTimestamp();
            Assert.Equal(GuestExit.Spinning, runner.Run());
            Assert.True(Stopwatch.GetElapsedTime(started) >= Limit, "the wait of the thread before counted");
        }
    }

    [NativeFact]
    public void WithoutALimitAWaitGoesOn()
    {
        lock (GuestMemory.Gate)
        {
            using var runner = Start(Wait);
            var address = (nint)GuestMemory.Data;
            var helper = new Thread(() =>
            {
                Thread.Sleep(50);
                Volatile.Write(ref *(ulong*)address, 1);
            });
            helper.Start();
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            helper.Join();
        }
    }

    /// <summary>
    /// A pause with a call or too much code before the jump back belongs to a loop that does more than wait, and one
    /// behind which nothing goes back to no loop at all.
    /// </summary>
    [NativeTheory]
    [InlineData("call")]
    [InlineData("long")]
    [InlineData("forward")]
    public void OtherPausesNeverEndTheRun(string shape)
    {
        lock (GuestMemory.Gate)
        {
            using var runner = Start(a =>
            {
                var again = a.CreateLabel();
                var function = a.CreateLabel();
                var end = a.CreateLabel();
                a.mov(ecx, 2000);
                a.Label(ref again);
                a.pause();
                switch (shape)
                {
                    case "call":
                        a.call(function);
                        break;
                    case "long":
                        for (var n = 0; n < 20; n++)
                        {
                            a.add(rax, 0x1234567);
                        }

                        break;
                    default:
                        a.jmp(end);
                        break;
                }

                a.dec(ecx);
                a.jnz(again);
                a.jmp(end);
                a.Label(ref function);
                a.inc(rax);
                a.ret();
                a.Label(ref end);
                a.nop();
            });
            runner.LimitSpinning(TimeSpan.Zero, Gap);
            Assert.Equal(GuestExit.StopAddress, runner.Run());
        }
    }

    /// <summary>The wait may be left between code that sets the flags and code that reads them, and all registers are in use.</summary>
    [NativeFact]
    public void AWaitThatIsInterruptedAtEveryPauseChangesNothing()
    {
        static void Build(Assembler a)
        {
            var again = a.CreateLabel();
            var odd = a.CreateLabel();
            a.xor(eax, eax);
            a.mov(ecx, 300);
            a.mov(rdx, 0x9E3779B97F4A7C15);
            a.Label(ref again);
            a.imul(rdx, rdx, 0x5DEECE6D);
            a.vmovq(xmm3, rdx);
            a.vpaddq(ymm9, ymm9, ymm3);
            a.add(r8, rdx);
            a.pause();
            a.adc(rax, rdx);
            a.setp(bl);
            a.pause();
            a.jp(odd);
            a.xor(rax, 0x55);
            a.Label(ref odd);
            a.add(r9, rbx);
            a.dec(ecx);
            a.jnz(again);
        }

        lock (GuestMemory.Gate)
        {
            var code = ControlFlowTests.Assemble(Build);
            var before = ControlFlowTests.Start((3, 0), (8, 5), (9, 7));
            var (expected, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Barriers);
            Assert.Equal(GuestExit.StopAddress, exit);

            using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
            runner.LimitSpinning(TimeSpan.Zero, Gap);
            var state = runner.State;
            (_, exit) = GuestProgram.Run(runner, before);
            var naps = 0;
            for (; exit == GuestExit.Spinning; naps++)
            {
                exit = runner.Run();
            }

            Assert.Equal(GuestExit.StopAddress, exit);
            Assert.Equal(600, naps);
            for (var n = 0; n < 16; n++)
            {
                Assert.Equal(expected.Gpr[n], state->Gpr[n]);
            }

            Assert.Equal(expected.Flags & 0x8D5, state->Flags & 0x8D5);
        }
    }
}
