// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Another thread reads the guest's registers while translated code runs (<see cref="GuestRunner.TryCapture"/>).</summary>
public sealed unsafe class CaptureTests
{
    private const int Rax = 0, Rcx = 1, Rdx = 2;
    private static readonly TimeSpan _patience = TimeSpan.FromSeconds(5);

    [NativeFact]
    public void ACaptureShowsTheRegistersOfOneMomentAndTheThreadRunsOn()
    {
        const int captures = 2000;
        RunCounter(runner =>
        {
            var last = 0ul;
            for (var capture = 0; capture < captures; capture++)
            {
                Assert.True(runner.TryCapture(out var state, _patience, out var thread));
                Assert.NotEqual(Environment.CurrentManagedThreadId, thread);
                Assert.InRange(state.Rip, GuestMemory.Code, GuestMemory.Code + 64);
                var count = state.Gpr[Rax];
                Assert.True(count > last || capture == 0, $"capture {capture}: {count} after {last}");
                Assert.Equal(count * 3, state.Gpr[Rcx]);
                Assert.Equal(count * 4, state.Gpr[Rdx]);
                Assert.Equal(count * 4, state.Lower[3 * 2]);
                Assert.Equal(count * 3, state.Upper[4 * 2]);
                last = count;
            }
        });
    }

    [NativeFact]
    public void ThreadsThatAskAtOnceAllGetAnAnswer()
    {
        const int captures = 1000;
        RunCounter(runner =>
        {
            var answers = 0;
            var askers = Enumerable.Range(0, 3).Select(_ => new Thread(() =>
            {
                for (var capture = 0; capture < captures; capture++)
                {
                    if (runner.TryCapture(out var state, _patience, out var _) && state.Gpr[Rdx] == state.Gpr[Rax] * 4)
                    {
                        Interlocked.Increment(ref answers);
                    }
                }
            })).ToArray();
            foreach (var asker in askers) asker.Start();
            foreach (var asker in askers) asker.Join();
            Assert.Equal(askers.Length * captures, answers);
        });
    }

    [NativeFact]
    public void ARunnerThatNobodyRunsDoesNotAnswerAndTheNextRunIsNotDisturbed()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(static a =>
            {
                var loop = a.CreateLabel();
                a.mov(ecx, 1000);
                a.Label(ref loop);
                a.inc(rax);
                a.dec(ecx);
                a.jnz(loop);
            }).CopyTo(GuestMemory.CodeBytes);
            var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
            var started = Stopwatch.GetTimestamp();
            Assert.False(runner.TryCapture(out _, _patience, out _));
            Assert.True(Stopwatch.GetElapsedTime(started) < _patience / 2);
            runner.State->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(1000ul, runner.State->Gpr[Rax]);
            runner.Dispose();
            Assert.False(runner.TryCapture(out _, _patience, out _));
        }
    }

    [NativeFact]
    public void ACaptureDoesNotHideThatTheCallerWantsTheThreadBack()
    {
        RunCounter(static runner =>
        {
            Interlocked.Or(ref runner.State->ExitRequested, GuestState.Leave);
            // Whether the thread answers before it has left is open.
            runner.TryCapture(out _, TimeSpan.FromMilliseconds(20), out _);
        }, GuestExit.Requested);
    }

    // rcx, rdx and two vectors follow rax, and all are in step wherever the loop goes back.
    private static void RunCounter(Action<SoleRunner> ask, GuestExit expected = GuestExit.StopAddress)
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(static a =>
            {
                var loop = a.CreateLabel();
                a.vpxor(xmm3, xmm3, xmm3);
                a.vpxor(ymm4, ymm4, ymm4);
                a.Label(ref loop);
                a.inc(rax);
                a.lea(rcx, __[rax + rax * 2]);
                a.lea(rdx, __[rcx + rax]);
                a.movq(xmm3, rdx);
                a.vmovq(xmm5, rcx);
                a.vinserti128(ymm4, ymm4, xmm5, 1);
                a.cmp(__qword_ptr[r15], 0);
                a.je(loop);
            }).CopyTo(GuestMemory.CodeBytes);
            GuestMemory.DataBytes.Clear();
            using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[15] = GuestMemory.Data;
            Exception? failure = null;
            var asker = new Thread(() =>
            {
                try
                {
                    // It is not waited for before it runs.
                    Assert.True(SpinWait.SpinUntil(() => runner.TryCapture(out _, _patience, out _), _patience));
                    ask(runner);
                }
                catch (Exception exception)
                {
                    failure = exception;
                }
                finally
                {
                    Volatile.Write(ref *(ulong*)GuestMemory.Data, 1);
                }
            });
            asker.Start();
            var exit = runner.Run();
            asker.Join();
            Assert.True(failure is null, failure?.ToString());
            Assert.Equal(expected, exit);
        }
    }
}
