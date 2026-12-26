// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Locked instructions beyond what single random instructions show.</summary>
public sealed class AtomicTests
{
    /// <summary>
    /// Four threads count in four ways. The last is a plain increment under a spin lock, so it also needs
    /// the lock to order the memory accesses around it.
    /// </summary>
    [NativeFact]
    public unsafe void ThreadsDoNotLoseUpdates()
    {
        const int threads = 4;
        const int rounds = 50_000;
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                var loop = a.CreateLabel();
                var retry = a.CreateLabel();
                var acquire = a.CreateLabel();
                a.Label(ref loop);
                a.mov(eax, 1);
                a.@lock.xadd(__qword_ptr[rdi], rax);
                a.@lock.inc(__dword_ptr[rdi + 64]);
                a.mov(rax, __qword_ptr[rdi + 128]);
                a.Label(ref retry);
                a.lea(rdx, __qword_ptr[rax + 1]);
                a.@lock.cmpxchg(__qword_ptr[rdi + 128], rdx);
                a.jne(retry);
                a.Label(ref acquire);
                a.mov(eax, 1);
                a.xchg(__dword_ptr[rdi + 192], eax);
                a.test(eax, eax);
                a.jnz(acquire);
                a.inc(__qword_ptr[rdi + 256]);
                a.mov(__dword_ptr[rdi + 192], 0);
                a.dec(rcx);
                a.jnz(loop);
            }).CopyTo(GuestMemory.CodeBytes);
            GuestMemory.DataBytes.Clear();
            var exits = new GuestExit[threads];
            var workers = Enumerable.Range(0, threads).Select(n => new Thread(() =>
            {
                using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
                runner.State->Rip = GuestMemory.Code;
                runner.State->Gpr[1] = rounds;
                runner.State->Gpr[7] = GuestMemory.Data;
                exits[n] = runner.Run();
            })).ToArray();
            Array.ForEach(workers, w => w.Start());
            Array.ForEach(workers, w => w.Join());
            Assert.All(exits, exit => Assert.Equal(GuestExit.StopAddress, exit));
            foreach (var offset in new[] { 0, 64, 128, 256 })
            {
                Assert.Equal(threads * (ulong)rounds, BitConverter.ToUInt64(GuestMemory.DataBytes[offset..]));
            }
        }
    }

    [OracleFact]
    public void PairsAreComparedAndExchanged()
    {
        var cases = new List<(byte[] Code, Machine Before)>();
        foreach (var wide in new[] { true, false })
        {
            var code = ControlFlowTests.Assemble(a =>
            {
                if (wide)
                {
                    a.@lock.cmpxchg16b(__xmmword_ptr[r15 + 16]);
                }
                else
                {
                    a.@lock.cmpxchg8b(__qword_ptr[r15 + 16]);
                }
            });

            // Equal, and different in the lower and in the upper half.
            foreach (var (low, high) in new[] { (0ul, 0ul), (1ul, 0ul), (0ul, 1ul), (1ul << 63, 0ul), (0ul, 1ul << 31) })
            {
                foreach (var flags in new uint[] { 0, 0x8D5 })
                {
                    var before = ControlFlowTests.Start((0, 0x1111_2222_3333_4444 ^ low), (2, 0x5555_6666_7777_8888 ^ high),
                        (3, 0xAAAA_BBBB_CCCC_DDDD), (1, 0x9999_0000_1234_5678));
                    before.Flags = flags;
                    BitConverter.TryWriteBytes(before.Data.AsSpan(16), wide ? 0x1111_2222_3333_4444ul : 0x7777_8888_3333_4444ul);
                    BitConverter.TryWriteBytes(before.Data.AsSpan(24), 0x5555_6666_7777_8888ul);
                    cases.Add((code, before));
                }
            }
        }

        MatchesRosetta(cases);
    }

    /// <summary>
    /// Follows the manuals and real CPUs, not Rosetta: the flags are those of "cmp accumulator, destination", and a
    /// register that is not written keeps all 64 bits.
    /// </summary>
    [NativeFact]
    public void CompareExchangeFollowsTheManuals()
    {
        ulong[] values = [0, 1, 5, 6, 0x80, 0x7FFF_FFFF, 0x8000_0000, 0x1234_5678_0000_0005, 0xFFFF_FFFF_FFFF_FFFF, 1ul << 63];
        const ulong source = 0xCAFE_F00D_1234_5678;
        (int Bits, Action<Assembler> Register, Action<Assembler> Memory, Action<Assembler> Compare)[] sizes =
        [
            (8, a => a.cmpxchg(dl, cl), a => a.@lock.cmpxchg(__byte_ptr[r15 + 8], cl), a => a.cmp(al, dl)),
            (16, a => a.cmpxchg(dx, cx), a => a.cmpxchg(__word_ptr[r15 + 8], cx), a => a.cmp(ax, dx)),
            (32, a => a.cmpxchg(edx, ecx), a => a.@lock.cmpxchg(__dword_ptr[r15 + 8], ecx), a => a.cmp(eax, edx)),
            (64, a => a.cmpxchg(rdx, rcx), a => a.cmpxchg(__qword_ptr[r15 + 8], rcx), a => a.cmp(rax, rdx)),
        ];
        lock (GuestMemory.Gate)
        {
            foreach (var (bits, register, memory, compare) in sizes)
            {
                var mask = bits == 64 ? ulong.MaxValue : (1ul << bits) - 1;
                foreach (var accumulator in values)
                {
                    foreach (var old in values)
                    {
                        var before = ControlFlowTests.Start((0, accumulator), (2, old), (1, source));
                        BitConverter.TryWriteBytes(before.Data.AsSpan(8), old);
                        var flags = Run(compare, before).Flags;
                        var equal = ((accumulator ^ old) & mask) == 0;
                        var changed = bits == 32 ? source & mask : (old & ~mask) | (source & mask);
                        var loaded = equal ? accumulator : bits == 32 ? old & mask : (accumulator & ~mask) | (old & mask);

                        var after = Run(register, before);
                        Assert.Equal((bits, accumulator, old, loaded), (bits, accumulator, old, after.Gpr[0]));
                        Assert.Equal((bits, accumulator, old, equal ? changed : old), (bits, accumulator, old, after.Gpr[2]));
                        Assert.Equal((bits, accumulator, old, flags), (bits, accumulator, old, after.Flags));

                        after = Run(memory, before);
                        Assert.Equal((bits, accumulator, old, loaded), (bits, accumulator, old, after.Gpr[0]));
                        Assert.Equal((bits, accumulator, old, equal ? (old & ~mask) | (source & mask) : old),
                            (bits, accumulator, old, BitConverter.ToUInt64(after.Data, 8)));
                        Assert.Equal((bits, accumulator, old, flags), (bits, accumulator, old, after.Flags));
                    }
                }
            }
        }

        static Machine Run(Action<Assembler> program, Machine before)
        {
            var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(program), before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.StopAddress, exit);
            return after;
        }
    }

    /// <summary>A bit number in a register can point far outside the operand, forwards and backwards.</summary>
    [OracleFact]
    public void BitNumbersInRegistersReachBeyondTheOperand()
    {
        var cases = new List<(byte[] Code, Machine Before)>();
        var programs = new Action<Assembler>[]
        {
            a => a.bt(__qword_ptr[r13], rcx), a => a.bts(__qword_ptr[r13], rcx), a => a.btr(__dword_ptr[r13 + 4], ecx),
            a => a.btc(__word_ptr[r13], cx), a => a.@lock.bts(__dword_ptr[r13], ecx), a => a.@lock.btr(__qword_ptr[r13 + 8], rcx),
            a => a.@lock.btc(__word_ptr[r13], cx),
        };
        foreach (var program in programs)
        {
            foreach (var bit in new[] { 0, 1, 15, 16, 31, 32, 63, 64, 100, 1000, -1, -16, -33, -64, -65, -999 })
            {
                var before = ControlFlowTests.Start((13, GuestMemory.Data + 1024), (1, (ulong)bit));
                before.Data.AsSpan(1024, 512).Fill(0xA5);
                before.Flags = (uint)bit & 0x8D5;
                cases.Add((ControlFlowTests.Assemble(program), before));
            }
        }

        MatchesRosetta(cases);
    }

    private static void MatchesRosetta(List<(byte[] Code, Machine Before)> cases)
    {
        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < cases.Count; n++)
            {
                var (after, exit) = GuestProgram.Translate(cases[n].Code, cases[n].Before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal(expected[n].Gpr, after.Gpr);
                Assert.Equal(expected[n].Flags, after.Flags);
                Assert.Equal(expected[n].Data, after.Data);
            }
        }
    }
}
