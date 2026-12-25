// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Calls, returns, loops, the stack, division and the ways translated code hands control back.</summary>
public sealed unsafe class ControlFlowTests
{
    internal static byte[] Assemble(Action<Assembler> build)
    {
        var assembler = new Assembler(64);
        build(assembler);
        return AssembleAt(assembler, GuestMemory.Code);
    }

    internal static byte[] AssembleAt(Assembler assembler, ulong address)
    {
        var writer = new ArrayWriter();
        assembler.Assemble(writer, address);
        return GuestProgram.WithExit(writer.ToArray());
    }

    internal static Machine Start(params (int Register, ulong Value)[] registers)
    {
        var machine = new Machine();
        machine.Gpr[4] = GuestMemory.Data + 4096;
        machine.Gpr[15] = GuestMemory.Data;
        foreach (var (register, value) in registers)
        {
            machine.Gpr[register] = value;
        }

        return machine;
    }

    /// <summary>fib(n) by naive recursion: conditional branches, near calls, returns, push and pop.</summary>
    private static byte[] Fibonacci() => Assemble(a =>
    {
        var fib = a.CreateLabel();
        var small = a.CreateLabel();
        var end = a.CreateLabel();
        a.call(fib);
        a.jmp(end);
        a.Label(ref fib);
        a.cmp(rdi, 2);
        a.jb(small);
        a.push(rbx);
        a.push(rdi);
        a.dec(rdi);
        a.call(fib);
        a.mov(rbx, rax);
        a.pop(rdi);
        a.sub(rdi, 2);
        a.call(fib);
        a.add(rax, rbx);
        a.pop(rbx);
        a.ret();
        a.Label(ref small);
        a.mov(rax, rdi);
        a.ret();
        a.Label(ref end);
        a.nop();
    });

    /// <summary>A checksum over memory with an indirect call, a parity branch and "leave".</summary>
    private static byte[] Checksum() => Assemble(a =>
    {
        var step = a.CreateLabel();
        var loop = a.CreateLabel();
        var even = a.CreateLabel();
        var end = a.CreateLabel();
        a.push(rbp);
        a.mov(rbp, rsp);
        a.sub(rsp, 64);
        a.lea(r12, __[step]);
        a.xor(eax, eax);
        a.xor(ecx, ecx);
        a.Label(ref loop);
        a.movzx(edx, __byte_ptr[r15 + rcx]);
        a.call(r12);
        a.inc(ecx);
        a.cmp(ecx, 2000);
        a.jl(loop);
        a.leave();
        a.jmp(end);
        a.Label(ref step);
        a.rol(rax, 7);
        a.xor(al, dl);
        a.jp(even);
        a.add(rax, 0x1234567);
        a.Label(ref even);
        a.imul(rax, rax, 0x01000193);
        a.ret(0);
        a.Label(ref end);
        a.nop();
    });

    [OracleFact]
    public void CompiledShapesMatchRosetta()
    {
        var cases = new List<(byte[] Code, Machine Before)>();
        for (ulong n = 0; n < 16; n++)
        {
            cases.Add((Fibonacci(), Start((7, n), (3, 0xB0B))));
            var machine = Start((5, 0xCAFE));
            new Random((int)n).NextBytes(machine.Data);
            cases.Add((Checksum(), machine));
        }

        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var i = 0; i < cases.Count; i++)
            {
                foreach (var ordering in new[] { MemoryOrdering.Hardware, MemoryOrdering.Barriers })
                {
                    var (after, exit) = GuestProgram.Translate(cases[i].Code, cases[i].Before, ordering);
                    Assert.Equal(GuestExit.StopAddress, exit);
                    Assert.Equal(expected[i].Gpr, after.Gpr);
                    Assert.Equal(expected[i].Data, after.Data);
                    Assert.Equal(expected[i].Flags, after.Flags);
                }
            }
        }
    }

    [OracleFact]
    public void DivisionMatchesRosetta()
    {
        var random = new Random(77);
        var cases = new List<(byte[] Code, Machine Before)>();
        for (var i = 0; i < 400; i++)
        {
            // The high half is smaller than the divisor's magnitude, so the quotient always fits.
            var divisor = ((ulong)random.NextInt64() | 1) >> random.Next(40);
            var high = divisor <= 2 ? 0 : (ulong)random.NextInt64() % (divisor / 2);
            var signed = i % 2 == 1;
            var wide = i % 4 < 2;
            var negative = signed && random.Next(2) == 0;
            cases.Add((Assemble(a =>
            {
                if (negative)
                {
                    a.neg(rbx);
                }

                switch (signed, wide)
                {
                    case (false, true): a.div(rbx); break;
                    case (true, true): a.idiv(__qword_ptr[r15 + 8]); break;
                    case (false, false): a.xor(edx, edx); a.or(ebx, 1); a.div(ebx); break;
                    default: a.cdq(); a.or(ebx, 0x100); a.idiv(ebx); break;
                }
            }), Start((0, (ulong)random.NextInt64()), (2, high), (3, divisor))));
            BitConverter.TryWriteBytes(cases[^1].Before.Data.AsSpan(8), negative ? 0 - divisor : divisor);
        }

        // 8 and 16 bits: dividends made from a quotient and a remainder that fit.
        for (var i = 0; i < 400; i++)
        {
            var limit = i % 4 < 2 ? 0x7F : 0x7FFF;
            var signed = i % 2 == 1;
            var divisor = random.Next(1, limit + 1) * (signed && random.Next(2) == 0 ? -1 : 1);
            long quotient = random.Next(0, limit + 1) * (signed && random.Next(2) == 0 ? -1 : 1);
            var remainder = random.Next(0, Math.Abs(divisor)) * (quotient * divisor < 0 ? -1 : 1);
            var dividend = (quotient * divisor) + remainder;
            cases.Add((Assemble(a =>
            {
                switch (signed, limit == 0x7F)
                {
                    case (false, true): a.div(bh); break;
                    case (true, true): a.idiv(bl); break;
                    case (false, false): a.div(bx); break;
                    default: a.idiv(__word_ptr[r15 + 8]); break;
                }
            }), Start((0, 0x1234_5678_0000_0000ul | (ushort)dividend), (2, 0x9999_8888_7777_0000ul | (ushort)(dividend >> 16)),
                (3, limit == 0x7F && !signed ? (ulong)divisor << 8 : (ulong)divisor))));
            BitConverter.TryWriteBytes(cases[^1].Before.Data.AsSpan(8), (short)divisor);
        }

        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var i = 0; i < cases.Count; i++)
            {
                var (after, exit) = GuestProgram.Translate(cases[i].Code, cases[i].Before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal(expected[i].Gpr, after.Gpr);
            }
        }
    }

    [NativeFact]
    public void ImpossibleDivisionsReportDivideErrorAtTheInstruction()
    {
        (Action<Assembler>, ulong Rax, ulong Rdx, ulong Rbx)[] programs =
        [
            (a => a.div(bl), 0xFFFF, 0, 1),
            (a => a.idiv(bl), 0x8000, 0, 0xFF),
            (a => a.div(bx), 0, 5, 5),
            (a => a.idiv(bx), 0, 0, 0),
            (a => a.div(rbx), 1, 0, 0),
            (a => a.div(ebx), 1, 0, 0),
            (a => a.div(rbx), 0, 5, 5),
            (a => a.div(ebx), 0, 5, 5),
            (a => a.idiv(rbx), 1ul << 63, ulong.MaxValue, ulong.MaxValue),
            (a => a.idiv(ebx), 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF),
            (a => a.idiv(rbx), 0, 1ul << 63, ulong.MaxValue),
        ];
        lock (GuestMemory.Gate)
        {
            foreach (var (build, rax, rdx, rbx) in programs)
            {
                var before = Start((0, rax), (2, rdx), (3, rbx));
                var (after, exit) = GuestProgram.Translate(Assemble(build), before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.DivideError, exit);
                Assert.Equal(before.Gpr, after.Gpr);
            }
        }
    }

    /// <summary>Not compared with Rosetta, which lets mulx read the dx from before the multiplication.</summary>
    [NativeFact]
    public void MulxSeesTheResultOfASmallMultiplication()
    {
        var code = Assemble(a =>
        {
            a.imul(bx);
            a.mulx(r9, r8, rcx);
            a.mov(dx, bx);
        });
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(code, Start((0, 0x7111), (2, 0x1234_5678_9ABC_DEF0), (3, 5), (1, 3)), MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.StopAddress, exit);
            Assert.Equal(0x1234_5678_9ABC_0002ul * 3, after.Gpr[8]);
            Assert.Equal(0ul, after.Gpr[9]);
        }
    }

    /// <summary>Everything an exit reports must be right, flags included, whatever comes after it.</summary>
    [OracleFact]
    public void FlagsAreRightAtEveryKindOfExit()
    {
        // The comparison's flags are all overwritten right behind the exiting instruction.
        (byte[] Exit, GuestExit Reason)[] exits =
        [
            ([0xD9, 0xFE], GuestExit.Unsupported), // fsin
            ([0x0F, 0xA2], GuestExit.System), // cpuid
            ([0x0F, 0x31], GuestExit.System), // rdtsc
            ([0xCC], GuestExit.Breakpoint),
            ([0x0F, 0x05], GuestExit.Syscall),
            ([0x0F, 0x0B], GuestExit.InvalidOpcode),
            ([0x48, 0xF7, 0xF1], GuestExit.DivideError),
        ];
        var before = Start((0, 5), (3, 9), (6, 1));
        byte[] compare = [0x48, 0x39, 0xD8];
        var expected = RosettaOracle.Run([(GuestProgram.WithExit(compare), before)])[0];
        Assert.NotEqual(0u, expected.Flags);
        lock (GuestMemory.Gate)
        {
            foreach (var (bytes, reason) in exits)
            {
                var (after, exit) = GuestProgram.Translate(
                    GuestProgram.WithExit([.. compare, .. bytes, 0x31, 0xD2]), before, MemoryOrdering.Hardware);
                Assert.Equal(reason, exit);
                Assert.Equal(expected.Flags, after.Flags);
                Assert.Equal(expected.Gpr, after.Gpr);
            }
        }
    }

    [NativeFact]
    public void AStopAddressEndsTheRunHoweverItIsReached()
    {
        lock (GuestMemory.Gate)
        {
            // inc eax; jmp +0 -> the stop, by a direct jump; then the same address by falling into it.
            foreach (var jump in new byte[][] { [0xEB, 0x00], [] })
            {
                byte[] code = [0xFF, 0xC0, .. jump, 0xFF, 0xC0, 0xC3];
                code.CopyTo(GuestMemory.CodeBytes);
                var stop = GuestMemory.Code + 2 + (ulong)jump.Length;
                using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Hardware, new GuestRange(stop, stop + 1)));
                for (var run = 1; run <= 3; run++)
                {
                    runner.State->Rip = GuestMemory.Code;
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                    Assert.Equal(stop, runner.State->Rip);
                    Assert.Equal((ulong)run, runner.State->Gpr[0]);
                }
            }
        }
    }

    /// <summary>An address that no code can have, which the return stack uses for its empty entries.</summary>
    [NativeFact]
    public void AReturnToNowhereIsReported()
    {
        const ulong nowhere = 1ul << 63;
        lock (GuestMemory.Gate)
        {
            Assemble(a =>
            {
                a.push(rax);
                a.ret();
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[0] = nowhere;
            runner.State->Gpr[4] = GuestMemory.Data + 4096;
            for (var n = 0; n < 2; n++)
            {
                Assert.Equal((GuestExit.UnmappedCode, nowhere), (runner.Run(), runner.State->Rip));
            }
        }
    }

    /// <summary>The exits of popfq are behind the region, however long that is.</summary>
    [NativeTheory]
    [InlineData(100)]
    [InlineData(1000)]
    [InlineData(3000)]
    public void PopfqReachesItsExitsFromTheStartOfALongFunction(int repetitions)
    {
        var before = Start((15, GuestMemory.Data));
        BitConverter.TryWriteBytes(before.Data, 0x246ul | (1ul << 18));
        var code = Assemble(a =>
        {
            var skip = a.CreateLabel();
            a.pushfq();
            a.popfq();
            a.test(eax, eax);
            a.jnz(skip);
            for (var n = 0; n < repetitions; n++)
            {
                a.mov(rax, __qword_ptr[r15 + 8]);
                a.add(rax, 0x12345);
                a.mov(__qword_ptr[r15 + 16], rax);
                a.adc(__dword_ptr[r15 + 24], eax);
            }

            // Asks for alignment checks, which are refused.
            a.push(__qword_ptr[r15]);
            a.popfq();
            a.Label(ref skip);
            a.nop();
        });
        lock (GuestMemory.Gate)
        {
            Assert.Equal(GuestExit.Unsupported, GuestProgram.Translate(code, before, MemoryOrdering.Barriers).Exit);
            before.Gpr[0] = 1;
            Assert.Equal(GuestExit.StopAddress, GuestProgram.Translate(code, before, MemoryOrdering.Barriers).Exit);
        }
    }

    /// <summary>
    /// Many branches over a region full of the longest instructions: more ARM64 code than a conditional branch can cross.
    /// </summary>
    [NativeTheory]
    [InlineData(1)]
    [InlineData(1500)]
    public void ARegionThatOutgrowsItsBranchesIsMadeSmaller(int branches)
    {
        var code = Assemble(a =>
        {
            var end = a.CreateLabel();
            var targets = Enumerable.Range(0, branches).Select(_ => a.CreateLabel()).ToArray();
            a.mov(ecx, __dword_ptr[r15]);
            foreach (var target in targets.Reverse())
            {
                a.dec(ecx);
                a.jz(target);
            }

            for (var n = 0; n < 4094 - (2 * branches); n++)
            {
                Gather(a);
            }

            a.jmp(end);
            for (var n = 0; n < branches; n++)
            {
                a.Label(ref targets[n]);
                Gather(a);
                a.add(rax, n + 1);
            }

            a.Label(ref end);
            a.nop();
        });

        // What makes a gather long enough is a look at the address of every element.
        var moved = new MovedRange(0x1000_0000_0000, 0x1000_0800_0000, 1ul << 45);
        var decoder = Decoder.Create(64, code, GuestMemory.Code);
        var gathers = new List<ulong>();
        while (decoder.IP < GuestMemory.Code + (ulong)code.Length)
        {
            var instruction = decoder.Decode();
            if (instruction.Mnemonic == Mnemonic.Vgatherdps)
            {
                gathers.Add(instruction.IP);
            }
        }

        lock (GuestMemory.Gate)
        {
            code.CopyTo(GuestMemory.CodeBytes);
            var sites = new SiteNotes();
            Assert.All(gathers, address => sites.Add(address, SiteNeed.LookUp));
            var translator = new RegionTranslator(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, true, moved, sites);
            Assert.NotNull(translator.Translate(GuestMemory.Code));

            // An attempt that fits holds 4096 instructions or more.
            Assert.InRange(translator.InstructionCount, 512, 4000);

            using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, moved));
            var first = runner.Code.Find(GuestMemory.Code, false);
            Assert.All(gathers, address => Assert.True(runner.Code.Note(address, SiteNeed.LookUp, first)));
            foreach (var taken in new[] { 1, branches })
            {
                // The branches go to the last target first, and everything behind a target runs.
                BitConverter.TryWriteBytes(GuestMemory.DataBytes, taken);
                var want = Enumerable.Range(0, branches).Where(n => n >= branches - taken).Sum(n => n + 1L);
                runner.State->Gpr[0] = 0;
                runner.State->Gpr[4] = GuestMemory.Data + Machine.DataSize;
                runner.State->Gpr[15] = GuestMemory.Data;
                runner.State->Rip = GuestMemory.Code;
                Assert.Equal((GuestExit.StopAddress, (ulong)want), (runner.Run(), runner.State->Gpr[0]));
            }
        }

        // With an empty mask it does nothing.
        static void Gather(Assembler a) => a.vgatherdps(ymm9, __ymmword_ptr.fs[rdi + ymm10 * 4 + 0x12345678], ymm11);
    }

    [NativeFact]
    public void UnreadableCodeIsReportedAndCanBeMappedLater()
    {
        lock (GuestMemory.Gate)
        {
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var code = GuestProgram.WithExit([0xFF, 0xE0]);
            foreach (var target in new[] { ulong.MaxValue, 0ul, 1ul, GuestMemory.Code + GuestMemory.CodeSize - 1 })
            {
                code.CopyTo(GuestMemory.CodeBytes);
                GuestMemory.CodeBytes[^1] = 0x48;
                runner.State->Rip = GuestMemory.Code;
                runner.State->Gpr[0] = target;
                Assert.Equal(GuestExit.UnmappedCode, runner.Run());
                Assert.Equal(target, runner.State->Rip);
            }

            // The same address with a whole instruction now runs: nothing about it was remembered.
            GuestMemory.CodeBytes[^1] = 0xCC;
            Assert.Equal(GuestExit.Breakpoint, runner.Run());
        }
    }

    [NativeFact]
    public void CallSitesShareOneTranslation()
    {
        const int calls = 400;
        lock (GuestMemory.Gate)
        {
            var code = Assemble(a =>
            {
                var loop = a.CreateLabel();
                var leaf = a.CreateLabel();
                var end = a.CreateLabel();
                a.mov(ecx, 3);
                a.Label(ref loop);
                for (var i = 0; i < calls; i++)
                {
                    a.call(leaf);
                }

                a.dec(ecx);
                a.jnz(loop);
                a.jmp(end);
                a.Label(ref leaf);
                a.inc(rax);
                a.ret();
                a.Label(ref end);
                a.nop();
            });
            code.CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[4] = GuestMemory.Data + 4096;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(3ul * calls, runner.State->Gpr[0]);
            Assert.InRange((long)runner.Code.CodeBytes, 1, code.Length * 16);
        }
    }

    [NativeFact]
    public void FsAndGsUseTheirBases()
    {
        lock (GuestMemory.Gate)
        {
            // mov rax, fs:[0x10]; mov rcx, gs:[rbx+rdx*8-8]; mov fs:[rbx], ecx; lea rsi, fs:[rbx+4]
            var code = GuestProgram.WithExit(
            [
                0x64, 0x48, 0x8B, 0x04, 0x25, 0x10, 0, 0, 0, 0x65, 0x48, 0x8B, 0x4C, 0xD3, 0xF8,
                0x64, 0x89, 0x0B, 0x64, 0x48, 0x8D, 0x73, 0x04,
            ]);
            code.CopyTo(GuestMemory.CodeBytes);
            var data = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(GuestMemory.DataBytes);
            data.Clear();
            data[2] = 0x1122_3344_5566_7788;
            data[64 + 4] = 0xAABB_CCDD_EEFF_0011;
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            runner.State->FsBase = GuestMemory.Data;
            runner.State->GsBase = GuestMemory.Data + 512;
            runner.State->Gpr[3] = 24;
            runner.State->Gpr[2] = 2;
            runner.State->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(0x1122_3344_5566_7788ul, runner.State->Gpr[0]);
            Assert.Equal(0xAABB_CCDD_EEFF_0011ul, runner.State->Gpr[1]);
            Assert.Equal(0xEEFF_0011ul, data[3]);
            Assert.Equal(28ul, runner.State->Gpr[6]);
        }
    }

    [NativeFact]
    public void AnUnsupportedInstructionStopsBeforeItWithEverythingBeforeItDone()
    {
        lock (GuestMemory.Gate)
        {
            // fsin: refused like the other transcendental functions of x87.
            var code = GuestProgram.WithExit([0x48, 0xFF, 0xC0, 0xD9, 0xFE, 0x48, 0xFF, 0xC0]);
            code.CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            runner.State->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.Unsupported, runner.Run());
            Assert.Equal(GuestMemory.Code + 3, runner.State->Rip);
            Assert.Equal(1ul, runner.State->Gpr[0]);
        }
    }

    [NativeFact]
    public void AnotherThreadCanBringAnEndlessLoopOutAndItCanResume()
    {
        lock (GuestMemory.Gate)
        {
            var code = Assemble(a =>
            {
                var loop = a.CreateLabel();
                a.Label(ref loop);
                a.inc(rax);
                a.cmp(__qword_ptr[r15], 0);
                a.je(loop);
            });
            code.CopyTo(GuestMemory.CodeBytes);
            GuestMemory.DataBytes.Clear();
            using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
            var state = runner.State;
            state->Rip = GuestMemory.Code;
            state->Gpr[15] = GuestMemory.Data;
            var address = (nint)state;
            var helper = new Thread(() =>
            {
                Thread.Sleep(30);
                Volatile.Write(ref ((GuestState*)address)->ExitRequested, 1);
            });
            helper.Start();
            Assert.Equal(GuestExit.Requested, runner.Run());
            helper.Join();
            var first = state->Gpr[0];
            Assert.True(first > 0);

            state->ExitRequested = 0;
            helper = new Thread(() =>
            {
                Thread.Sleep(30);
                Volatile.Write(ref *(ulong*)GuestMemory.Data, 1);
            });
            helper.Start();
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            helper.Join();
            Assert.True(state->Gpr[0] > first);
        }
    }

    [NativeFact]
    public void GarbageCollectionsDoNotWaitForTranslatedCode()
    {
        lock (GuestMemory.Gate)
        {
            var code = Assemble(a =>
            {
                var loop = a.CreateLabel();
                a.Label(ref loop);
                a.inc(rax);
                a.jmp(loop);
            });
            code.CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            runner.State->Rip = GuestMemory.Code;
            var address = (nint)runner.State;
            var collections = 0;
            var collector = new Thread(() =>
            {
                for (; collections < 20; collections++)
                {
                    GC.Collect();
                }

                Volatile.Write(ref ((GuestState*)address)->ExitRequested, 1);
            });
            collector.Start();
            Assert.Equal(GuestExit.Requested, runner.Run());
            Assert.True(collector.Join(TimeSpan.FromSeconds(20)));
            Assert.Equal(20, collections);
        }
    }

    internal sealed class ArrayWriter : CodeWriter
    {
        private readonly List<byte> _bytes = [];

        public override void WriteByte(byte value) => _bytes.Add(value);

        public byte[] ToArray() => [.. _bytes];
    }
}
