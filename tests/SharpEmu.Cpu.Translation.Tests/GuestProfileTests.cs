// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.RegularExpressions;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

public sealed unsafe class GuestProfileTests
{
    /// <summary>A thread in a loop is found in the loop, under its own name, and at the guest's addresses.</summary>
    [NativeFact]
    public void AReportNamesTheInstructionsOfALoopAndItsThread()
    {
        const ulong Loop = GuestMemory.Code + 5;
        var assembler = new Assembler(64);
        var again = assembler.CreateLabel();
        assembler.mov(ecx, 1);
        assembler.Label(ref again);
        assembler.add(rax, 3);
        assembler.xor(rdx, rax);
        assembler.jmp(again);
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.AssembleAt(assembler, GuestMemory.Code).CopyTo(GuestMemory.CodeBytes);
            using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, default, 1 << 20, true);
            using var runner = new GuestRunner(code);
            runner.State->Gpr[4] = GuestMemory.Data + 4096;
            runner.State->Rip = GuestMemory.Code;
            var thread = new Thread(() => runner.Run()) { Name = "profiled loop" };
            var lines = new ConcurrentQueue<string>();
            thread.Start();
            using (new GuestProfile(code, TimeSpan.FromMilliseconds(200), lines.Enqueue))
            {
                var deadline = Stopwatch.StartNew();
                while (!lines.Any(line => line.Contains("'profiled loop'")) && deadline.Elapsed < TimeSpan.FromSeconds(20))
                {
                    Thread.Sleep(10);
                }
            }

            runner.State->ExitRequested = 1;
            thread.Join();
            var report = lines.First(line => line.Contains("'profiled loop'"));
            var places = Regex.Matches(report, "0x([0-9A-F]+):").Select(match => Convert.ToUInt64(match.Groups[1].Value, 16)).ToArray();
            Assert.NotEmpty(places);
            Assert.All(places, place => Assert.InRange(place, Loop, Loop + 9));
        }
    }
}
