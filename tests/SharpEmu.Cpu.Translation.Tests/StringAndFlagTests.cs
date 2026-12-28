// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using Xunit.Abstractions;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Instructions the random generator cannot make: implicit operands, counted loops and system instructions.</summary>
public sealed unsafe class StringAndFlagTests(ITestOutputHelper output)
{
    private const int Tracked = 0x8D5;

    private static readonly byte[][] Prefixes = [[], [0xF3], [0xF2]];

    /// <summary>
    /// Every size, prefix and direction, with counts around the chunk size and copies that overlap in both directions.
    /// </summary>
    [OracleFact]
    public void StringInstructionsMatchRosetta()
    {
        var random = new Random(11);
        var cases = new List<(byte[] Code, Machine Before)>();
        var names = new List<string>();
        foreach (var (opcode, compares) in new[] { (0xA4, false), (0xAA, false), (0xAC, false), (0xAE, true), (0xA6, true) })
        {
            foreach (var prefix in Prefixes)
            {
                if (prefix is [0xF2] && !compares)
                {
                    continue;
                }

                for (var size = 0; size < 4; size++)
                {
                    byte[] instruction = size switch
                    {
                        0 => [.. prefix, (byte)opcode],
                        1 => [0x66, .. prefix, (byte)(opcode + 1)],
                        2 => [.. prefix, (byte)(opcode + 1)],
                        _ => [.. prefix, 0x48, (byte)(opcode + 1)],
                    };
                    foreach (var down in new[] { false, true })
                    {
                        foreach (var distance in new[] { 0, 1, 7, 8, 9, 16, 31, 32, 33, -1, -7, -8, -9, -16, -31, -32, -33, 700 })
                        {
                            foreach (var count in new[] { 0, 1, 3, 4, 5, 15, 31, 33, 70 })
                            {
                                cases.Add((GuestProgram.WithExit(down ? [0xFD, .. instruction, 0xFC] : instruction),
                                    Memory(random, distance, count, 1 << size, compares)));
                                names.Add($"{Convert.ToHexString(instruction)} down {down} distance {distance} count {count}");
                            }
                        }
                    }
                }
            }
        }

        var expected = RosettaOracle.Run(cases);
        var failures = new List<string>();
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < cases.Count; n++)
            {
                foreach (var ordering in Enum.GetValues<MemoryOrdering>())
                {
                    var (after, exit) = GuestProgram.Translate(cases[n].Code, cases[n].Before, ordering);
                    if (exit != GuestExit.StopAddress || !after.Gpr.AsSpan().SequenceEqual(expected[n].Gpr) ||
                        !after.Data.AsSpan().SequenceEqual(expected[n].Data) || after.Flags != expected[n].Flags)
                    {
                        failures.Add($"{names[n]} {ordering}: {exit}, flags {after.Flags:X} for {expected[n].Flags:X}, " +
                            $"rcx {after.Gpr[1]:X} for {expected[n].Gpr[1]:X}");
                    }
                }
            }
        }

        output.WriteLine($"{cases.Count} programs, {failures.Count} differ");
        Assert.True(failures.Count == 0, string.Join('\n', failures.Take(20)));
    }

    /// <summary>rsi and rdi in the middle of the data; for compares, mostly equal elements so that repeats go on.</summary>
    private static Machine Memory(Random random, int distance, int count, int size, bool compares)
    {
        var machine = new Machine { Flags = (uint)random.Next() & Tracked };
        machine.Gpr[0] = (ulong)random.NextInt64();
        machine.Gpr[1] = (ulong)count;
        machine.Gpr[6] = GuestMemory.Data + 1500;
        machine.Gpr[7] = GuestMemory.Data + 1500 + (ulong)distance;
        machine.Gpr[4] = GuestMemory.Data + 4000;
        random.NextBytes(machine.Data);
        if (compares)
        {
            var fill = (byte)machine.Gpr[0];
            if (random.Next(2) == 0)
            {
                machine.Gpr[0] = 0x0101_0101_0101_0101ul * fill;
            }

            machine.Data.AsSpan(700, 2400).Fill(fill);
            for (var n = random.Next(3); n > 0; n--)
            {
                machine.Data[1500 + distance + random.Next(-20 * size, 20 * size)] ^= (byte)random.Next(256);
            }
        }

        return machine;
    }

    [OracleFact]
    public void CountedLoopsMatchRosetta()
    {
        Action<Assembler>[] programs =
        [
            a =>
            {
                var again = a.CreateLabel();
                a.Label(ref again);
                a.add(rax, rcx);
                a.loop(again);
            },
            a =>
            {
                var again = a.CreateLabel();
                a.Label(ref again);
                a.inc(rax);
                a.cmp(rax, 5);
                a.loopne(again);
                a.setz(dl);
            },
            a =>
            {
                var again = a.CreateLabel();
                a.Label(ref again);
                a.inc(rax);
                a.test(rax, 8);
                a.loope(again);
                a.setz(dl);
            },
            a =>
            {
                var end = a.CreateLabel();
                a.cmp(rcx, 3);
                a.jrcxz(end);
                a.inc(rax);
                a.Label(ref end);
                a.adc(rax, 0);
            },
        ];
        var cases = programs.SelectMany(p => new ulong[] { 0, 1, 2, 3, 20 }.Where(c => c != 0 || p == programs[3]).Select(c =>
            (ControlFlowTests.Assemble(p), ControlFlowTests.Start((1, c))))).ToList();
        Compare(cases);
    }

    /// <summary>All 64 flag values through pushfq, popfq, lahf and sahf, with the direction flag.</summary>
    [OracleFact]
    public void FlagsMoveToAndFromRegistersAndMemory()
    {
        var cases = new List<(byte[], Machine)>();
        for (var n = 0; n < 64; n++)
        {
            var flags = (uint)((n & 1) | (n & 2) << 1 | (n & 4) << 2 | (n & 24) << 3 | (n & 32) << 6);
            var before = ControlFlowTests.Start((3, flags | (n % 3 == 0 ? 0x400u : 0)));
            before.Flags = flags ^ Tracked;
            cases.Add((ControlFlowTests.Assemble(a =>
            {
                a.pushfq();
                a.pop(r8);
                a.lahf();
                a.mov(r9, rax);
                a.or(rbx, 0x202);
                a.push(rbx);
                a.popfq();
                a.pushfq();
                a.pop(r10);
                a.setb(r11b);
                a.seto(r12b);
                a.mov(rax, r8);
                a.sahf();
                a.lahf();
                a.cld();
                a.lea(rsi, __[r15 + 64]);
                a.lodsb();
            }), before));
            var popped = ControlFlowTests.Start((3, flags | 0x202));
            popped.Flags = flags ^ Tracked;
            cases.Add((ControlFlowTests.Assemble(a =>
            {
                a.push(rbx);
                a.popfq();
            }), popped));
        }

        Compare(cases);
    }

    /// <summary>Single-stepping through the trap flag is not implemented, so a popfq that sets it must not run.</summary>
    [NativeFact]
    public void PoppingTheTrapFlagIsRefused()
    {
        var before = ControlFlowTests.Start((3, 0x302));
        before.Flags = 0x041;
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(a =>
            {
                a.push(rbx);
                a.popfq();
            }), before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.Unsupported, exit);
            Assert.Equal(before.Gpr[4] - 8, after.Gpr[4]);
            Assert.Equal(0x041u, after.Flags);
        }
    }

    /// <summary>The caller answers cpuid and its like, moves on, and the rest is not translated a second time.</summary>
    [NativeFact]
    public void SystemInstructionsAreLeftToTheCaller()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                a.cmp(rcx, 4);
                a.cpuid();
                a.adc(rax, rbx);
                a.rdtsc();
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            state->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.System, runner.Run());
            Assert.Equal(GuestMemory.Code + 4, state->Rip);
            var translated = runner.Code.CodeBytes;
            state->Gpr[0] = 10;
            state->Gpr[3] = 20;
            state->Rip += 2;
            Assert.Equal(GuestExit.System, runner.Run());
            Assert.Equal(31ul, state->Gpr[0]);
            Assert.Equal(translated, runner.Code.CodeBytes);
            state->Rip += 2;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
        }
    }

    [OracleFact]
    public void EnterMatchesRosetta() => Compare(
    [
        (ControlFlowTests.Assemble(a =>
        {
            a.enter(48, 0);
            a.mov(__qword_ptr[rbp - 8], rcx);
            a.mov(rax, rsp);
            a.leave();
        }), ControlFlowTests.Start((1, 77), (5, 1234))),
    ]);

    /// <summary>Rosetta lacks SSE4a, so these are worked out by hand from AMD's description.</summary>
    [NativeTheory]
    [InlineData("660F78C00804", 0x0123_4567_89AB_CDEFul, 0ul, 0ul, 0xDEul)] // extrq xmm0, 8, 4
    [InlineData("660F78C00000", 0x0123_4567_89AB_CDEFul, 0ul, 0ul, 0x0123_4567_89AB_CDEFul)] // extrq xmm0, 0, 0
    [InlineData("660F79C1", 0x0123_4567_89AB_CDEFul, 0x3010ul, 0ul, 0x0123ul)] // extrq xmm0, xmm1: 16 bits from bit 48
    [InlineData("F20F78C1100C", 0x0123_4567_89AB_CDEFul, 0xFFFF_5678ul, 0ul, 0x0123_4567_8567_8DEFul)] // insertq xmm0, xmm1, 16, 12
    [InlineData("F20F79C1", 0x0123_4567_89AB_CDEFul, 0xFFFF_5678ul, 0x0C10ul, 0x0123_4567_8567_8DEFul)] // insertq xmm0, xmm1
    [InlineData("F20F79C1", 0x0123_4567_89AB_CDEFul, 0xFFFF_5678ul, 0ul, 0xFFFF_5678ul)] // the whole quadword
    public void BitFieldsFollowTheManual(string bytes, ulong target, ulong source, ulong control, ulong result)
    {
        var before = new Machine();
        BitConverter.TryWriteBytes(before.Ymm.AsSpan(0), target);
        BitConverter.TryWriteBytes(before.Ymm.AsSpan(8), ulong.MaxValue);
        BitConverter.TryWriteBytes(before.Ymm.AsSpan(32), source);
        BitConverter.TryWriteBytes(before.Ymm.AsSpan(40), control);
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(GuestProgram.WithExit(Convert.FromHexString(bytes)), before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.StopAddress, exit);
            Assert.Equal(result, BitConverter.ToUInt64(after.Ymm, 0));
            Assert.Equal(0ul, BitConverter.ToUInt64(after.Ymm, 8));
        }
    }

    private static void Compare(List<(byte[] Code, Machine Before)> cases)
    {
        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < cases.Count; n++)
            {
                foreach (var ordering in Enum.GetValues<MemoryOrdering>())
                {
                    var (after, exit) = GuestProgram.Translate(cases[n].Code, cases[n].Before, ordering);
                    Assert.Equal((n, GuestExit.StopAddress), (n, exit));
                    Assert.Equal(expected[n].Gpr, after.Gpr);
                    Assert.Equal(expected[n].Data, after.Data);
                    Assert.Equal((n, expected[n].Flags), (n, after.Flags));
                }
            }
        }
    }
}
