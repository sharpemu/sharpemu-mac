// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Guest memory that is not where its addresses say.</summary>
public sealed unsafe partial class MovedRangeTests
{
    private const ulong Start = 0x1000_0000_0000;
    private const ulong End = 0x1000_0800_0000;
    private const ulong Offset = 1ul << 45;
    private const ulong Ordinary = 0x1000_4000_0000;
    private const int AreaBytes = 65536;
    private const int WindowBytes = 1024;
    private static readonly MovedRange Range = new(Start, End, Offset);

    static MovedRangeTests()
    {
        // Memory on both sides of both ends, and nothing at the moved addresses themselves.
        foreach (var address in new[] { Start - AreaBytes, Start + Offset, End + Offset - AreaBytes, End, Ordinary - AreaBytes, Ordinary })
        {
            if (mmap((void*)address, AreaBytes, 3, 0x1002, -1, 0) != (void*)address)
            {
                throw new InvalidOperationException($"Guest address 0x{address:X} is taken in this process.");
            }
        }
    }

    public static TheoryData<string> Forms => [.. Instructions.Keys];

    /// <summary>rdi points at the data, rsi 256 bytes behind it, rcx is a small number and rbx an index.</summary>
    private static readonly Dictionary<string, Action<Assembler>> Instructions = new()
    {
        ["load"] = a => a.mov(rax, __qword_ptr[rdi + 8]),
        ["load by index"] = a => a.movsx(rax, __word_ptr[rdi + rbx * 4 - 6]),
        ["load through rsp"] = a => { a.mov(rdx, rsp); a.mov(rsp, rdi); a.mov(rax, __qword_ptr[rsp + 16]); a.mov(rsp, rdx); },
        ["load over a pointer"] = a => a.mov(rdi, __qword_ptr[rdi]),
        ["load from a constant"] = a => a.mov(rax, __qword_ptr[Start + 0x4008]),
        ["store"] = a => a.mov(__dword_ptr[rdi + 0x7C], eax),
        ["store a high byte"] = a => a.mov(__byte_ptr[rdi + 3], ah),
        ["store far away"] = a => a.mov(__qword_ptr[rdi + 0x1234], rax),
        ["store an immediate"] = a => a.mov(__word_ptr[rdi], 0x1234),
        ["add"] = a => a.add(__dword_ptr[rdi], eax),
        ["add from memory"] = a => a.add(rax, __qword_ptr[rdi]),
        ["sbb"] = a => { a.stc(); a.sbb(__qword_ptr[rdi], rax); a.pushfq(); a.pop(rdx); },
        ["flags pass a look"] = a => { a.cmp(eax, ecx); a.mov(rdx, __qword_ptr[rdi]); a.setb(al); a.setp(ah); a.adc(rdx, 0); },
        ["neg"] = a => a.neg(__byte_ptr[rdi]),
        ["shift by cl"] = a => a.shl(__qword_ptr[rdi], cl),
        ["rcl"] = a => a.rcl(__dword_ptr[rdi], cl),
        ["shld"] = a => a.shld(__dword_ptr[rdi], eax, cl),
        ["mul"] = a => a.mul(__qword_ptr[rdi]),
        ["div"] = a => { a.xor(edx, edx); a.div(__dword_ptr[rsi]); },
        ["wide div"] = a => { a.mov(edx, 1); a.or(__byte_ptr[rsi + 7], 0x40); a.div(__qword_ptr[rsi]); },
        ["lock add"] = a => a.@lock.add(__qword_ptr[rdi], rax),
        ["lock neg"] = a => a.@lock.neg(__dword_ptr[rdi]),
        ["lock xadd"] = a => a.@lock.xadd(__dword_ptr[rdi], eax),
        ["xchg"] = a => a.xchg(__byte_ptr[rdi], al),
        ["cmpxchg fails"] = a => { a.@lock.cmpxchg(__dword_ptr[rdi], ecx); a.sete(dl); },
        ["cmpxchg succeeds"] = a => { a.mov(rax, __qword_ptr[rdi]); a.@lock.cmpxchg(__qword_ptr[rdi], rcx); a.sete(dl); },
        ["cmpxchg16b"] = a => a.@lock.cmpxchg16b(__xmmword_ptr[rdi]),
        ["bt far away"] = a => { a.mov(edx, 0x923); a.bt(__dword_ptr[rdi], edx); a.setb(al); },
        ["lock bts far below"] = a => { a.mov(rdx, -0x105); a.@lock.bts(__qword_ptr[rdi], rdx); a.setb(al); },
        ["btc"] = a => a.btc(__word_ptr[rdi], 5),
        ["push from memory"] = a => { a.push(__qword_ptr[rdi]); a.pop(rax); },
        ["pop to memory"] = a => { a.push(rax); a.pop(__qword_ptr[rdi + 24]); },
        ["call through memory"] = a =>
        {
            var target = a.CreateLabel();
            var over = a.CreateLabel();
            a.lea(rax, __[target]);
            a.mov(__qword_ptr[rdi], rax);
            a.call(__qword_ptr[rdi]);
            a.jmp(over);
            a.Label(ref target);
            a.inc(rcx);
            a.ret();
            a.Label(ref over);
            a.mov(__qword_ptr[rdi], rcx);
            a.xor(eax, eax);
        },
        ["lea"] = a => { a.lea(rax, __[rdi + rbx * 2 + 5]); a.sub(rax, rdi); },
        ["movbe"] = a => a.movbe(rax, __qword_ptr[rdi]),
        ["crc32"] = a => a.crc32(eax, __byte_ptr[rdi + 1]),
        ["xlatb"] = a => { a.mov(rbx, rdi); a.xlatb(); a.xor(ebx, ebx); },
        ["movsq"] = a => a.movsq(),
        ["lodsw"] = a => a.lodsw(),
        ["stosb"] = a => a.stosb(),
        ["scasd"] = a => { a.scasd(); a.setb(al); },
        ["cmpsb"] = a => { a.cmpsb(); a.setb(al); },
        ["rep movsb"] = a => { a.mov(ecx, 213); a.rep.movsb(); },
        ["rep movsb over itself"] = a => { a.lea(rsi, __[rdi - 3]); a.mov(ecx, 100); a.rep.movsb(); },
        ["rep movsd down"] = a => { a.mov(ecx, 21); a.std(); a.rep.movsd(); a.cld(); },
        ["rep stosw"] = a => { a.mov(ecx, 77); a.rep.stosw(); },
        ["repne scasb"] = a => { a.mov(ecx, 200); a.mov(al, __byte_ptr[rdi + 90]); a.repne.scasb(); },
        ["movups"] = a => { a.movups(xmm1, __xmmword_ptr[rdi + 1]); a.movups(__xmmword_ptr[rdi + 100], xmm1); },
        ["movss"] = a => { a.movss(xmm1, __dword_ptr[rdi]); a.movss(__dword_ptr[rdi + 40], xmm2); },
        ["vmovups"] = a => { a.vmovups(ymm1, __ymmword_ptr[rdi + 0x43]); a.vmovups(__ymmword_ptr[rdi], ymm2); },
        ["vaddps"] = a => a.vaddps(ymm3, ymm2, __ymmword_ptr[rdi]),
        ["pshufb"] = a => a.pshufb(xmm1, __xmmword_ptr[rdi]),
        ["pinsrb and pextrw"] = a => { a.pinsrb(xmm1, __byte_ptr[rdi + 9], 3); a.pextrw(__word_ptr[rdi + 2], xmm1, 1); },
        ["movhps"] = a => { a.movhps(xmm1, __qword_ptr[rdi]); a.movhps(__qword_ptr[rdi + 8], xmm2); },
        ["vbroadcastf128"] = a => a.vbroadcastf128(ymm1, __xmmword_ptr[rdi]),
        ["vextractf128"] = a => a.vextractf128(__xmmword_ptr[rdi], ymm2, 1),
        ["vmaskmovps"] = a => { a.vmaskmovps(ymm1, ymm2, __ymmword_ptr[rdi]); a.vmaskmovps(__ymmword_ptr[rdi + 64], ymm2, ymm3); },
        ["maskmovdqu"] = a => a.maskmovdqu(xmm1, xmm2),
        ["vcvtps2ph"] = a => { a.vcvtps2ph(__xmmword_ptr[rdi], ymm2, 0); a.vcvtph2ps(ymm1, __xmmword_ptr[rdi]); },
        ["cvtsi2sd"] = a => a.cvtsi2sd(xmm1, __dword_ptr[rdi]),
        ["vgatherdps"] = a =>
        {
            a.mov(eax, 40);
            a.vmovd(xmm4, eax);
            a.vpbroadcastd(ymm4, xmm4);
            a.vcmpps(ymm5, ymm5, ymm5, 15);
            a.vgatherdps(ymm1, __[rdi + ymm4 * 4 + 12], ymm5);
        },
        ["stmxcsr"] = a => { a.stmxcsr(__dword_ptr[rdi]); a.ldmxcsr(__dword_ptr[rdi]); },
        ["clflush"] = a => a.clflush(__byte_ptr[rdi]),
        ["clzero"] = a => { a.mov(rax, rdi); a.clzero(); a.xor(eax, eax); },
        ["fld and fstp"] = a => { a.fld(__qword_ptr[rdi]); a.fstp(__tword_ptr[rdi + 16]); },
        ["fild and fistp"] = a => { a.fild(__dword_ptr[rdi]); a.fistp(__qword_ptr[rdi + 16]); },
        ["pcmpistri"] = a => a.pcmpistri(xmm1, __xmmword_ptr[rdi], 0),
        ["fxsave"] = a => a.fxsave(__[rdi]),
        ["segment"] = a => { a.mov(rax, rdi); a.wrgsbase(rax); a.xor(eax, eax); a.mov(rdx, __qword_ptr.gs[8]); a.wrgsbase(rax); },
    };

    [NativeTheory]
    [MemberData(nameof(Forms))]
    public void AnInstructionDoesThereWhatItDoesElsewhere(string name)
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => { Instructions[name](a); a.nop(); }).CopyTo(GuestMemory.CodeBytes);
            foreach (var ordering in Enum.GetValues<MemoryOrdering>())
            {
                var expected = Run(ordering, Ordinary + 0x4000, Ordinary + 0x4000, out var expectedData, out _);
                foreach (var (guest, host) in new[] { (Start + 0x4000, Start + Offset + 0x4000), (End - 0x4000, End + Offset - 0x4000) })
                {
                    if (name == "load from a constant" && guest != Start + 0x4000)
                    {
                        continue;
                    }

                    var actual = Run(ordering, guest, host, out var data, out var sites);
                    // Managed code always looks, and lea does not access anything.
                    var never = name is "lea" or "fld and fstp" or "fild and fistp" or "pcmpistri" or "fxsave";
                    Assert.Equal(never ? 0 : 1, Math.Min(sites, 1));
                    for (var n = 0; n < 16; n++)
                    {
                        // The registers that point at the data still name the guest's address.
                        Assert.Equal((n, expected.Gpr[n]), (n, Math.Abs((long)(actual.Gpr[n] - guest)) < 0x2000 ? actual.Gpr[n] - guest + Ordinary + 0x4000 : actual.Gpr[n]));
                    }

                    Assert.Equal(expected.Flags, actual.Flags);
                    Assert.Equal(expected.Mxcsr, actual.Mxcsr);
                    for (var n = 0; n < 32; n++)
                    {
                        Assert.Equal((n, expected.Lower[n], expected.Upper[n]), (n, actual.Lower[n], actual.Upper[n]));
                    }

                    Assert.Equal(expectedData, data);
                }
            }
        }
    }

    private const int DataBefore = 512;
    private const int DataBytes = 8192;

    private static GuestState Run(MemoryOrdering ordering, ulong guest, ulong host, out byte[] data, out int sites)
    {
        var bytes = new byte[DataBytes];
        new Random(5).NextBytes(bytes);
        if (guest - Start < End - Start)
        {
            // "load from a constant" names an address of the moved range in both runs.
            *(ulong*)(Start + Offset + 0x4008) = 0x1122_3344_5566_7788;
        }

        var window = new Span<byte>((void*)(host - DataBefore), DataBytes);
        bytes.CopyTo(window);
        *(ulong*)(Start + Offset + 0x4008) = BitConverter.ToUInt64(bytes, DataBefore + 8);
        using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, ordering, GuestProgram.Stops, Range));
        var state = runner.State;
        var random = new Random(9);
        for (var n = 0; n < 16; n++)
        {
            state->Gpr[n] = (ulong)random.NextInt64();
        }

        for (var n = 0; n < 32; n++)
        {
            state->Lower[n] = (ulong)random.NextInt64() ^ ((ulong)n << 63);
            state->Upper[n] = (ulong)random.NextInt64() ^ ((ulong)n << 63);
        }

        state->Gpr[0] = 0x1234_5678_8765_4321;
        state->Gpr[1] = 7;
        state->Gpr[3] = 3;
        state->Gpr[4] = GuestMemory.Data + Machine.DataSize;
        state->Gpr[7] = guest;
        state->Gpr[6] = guest + 256;
        state->Rip = GuestMemory.Code;
        Assert.Equal(GuestExit.StopAddress, runner.Run());
        data = window.ToArray();
        sites = runner.Code.MovedSiteCount;
        return *state;
    }

    /// <summary>Both pointers cross both ends of the range, up and down, by every element size.</summary>
    [NativeTheory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(4, false)]
    [InlineData(8, false)]
    [InlineData(1, true)]
    [InlineData(8, true)]
    public void AStringRunsOverTheEndsOfTheRange(int size, bool down)
    {
        const int length = 4096;
        var pattern = new byte[length];
        new Random(3).NextBytes(pattern);
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                if (down)
                {
                    a.std();
                }

                switch (size)
                {
                    case 1: a.rep.movsb(); break;
                    case 2: a.rep.movsw(); break;
                    case 4: a.rep.movsd(); break;
                    default: a.rep.movsq(); break;
                }

                a.cld();
                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            foreach (var ordering in Enum.GetValues<MemoryOrdering>())
            {
                foreach (var (from, to) in new[]
                {
                    (Ordinary, Start - 1024), (Ordinary, End - 1024), (Start - 2048, Ordinary), (End - 2048, Ordinary),
                    (Start - 1024, End - 2048), (End - 1000, Start - 3000), (Start - 1000, Start + 0x2000 - 24),
                })
                {
                    Write(from, pattern);
                    Write(to - 8, new byte[length + 16]);
                    using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, ordering, GuestProgram.Stops, Range));
                    var state = runner.State;
                    var first = down ? (ulong)(length - size) : 0;
                    state->Gpr[1] = (ulong)(length / size);
                    state->Gpr[4] = GuestMemory.Data + Machine.DataSize;
                    state->Gpr[6] = from + first;
                    state->Gpr[7] = to + first;
                    state->Rip = GuestMemory.Code;
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                    Assert.Equal(0ul, state->Gpr[1]);
                    Assert.Equal(from + (down ? (ulong)-size : length), state->Gpr[6]);
                    Assert.Equal(to + (down ? (ulong)-size : length), state->Gpr[7]);
                    Assert.Equal(pattern, Read(to, length));
                    Assert.Equal(new byte[8], Read(to - 8, 8));
                    Assert.Equal(new byte[8], Read(to + length, 8));
                    Assert.Equal(1, runner.Code.MovedSiteCount);
                }
            }
        }
    }

    [NativeFact]
    public void ALoopFaultsOnceForAllItsInstructionsThatMeetTheRange()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                var again = a.CreateLabel();
                a.Label(ref again);
                a.add(rax, __qword_ptr[rdi]);
                a.mov(__qword_ptr[rdi + 8], rax);
                a.add(rdx, __qword_ptr[rsi]);
                a.dec(rcx);
                a.jne(again);
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, Range));
            var faults = 0;
            runner.FaultResolver = (_, _) =>
            {
                faults++;
                return false;
            };
            Write(Start, new byte[16]);
            Write(Start, [2]);
            Write(Ordinary, new byte[8]);
            for (var round = 0; round < 3; round++)
            {
                var state = runner.State;
                state->Gpr[0] = 0;
                state->Gpr[1] = 1000;
                state->Gpr[7] = Start;
                state->Gpr[6] = Ordinary;
                state->Rip = GuestMemory.Code;
                Assert.Equal(GuestExit.StopAddress, runner.Run());
                Assert.Equal(2000ul, state->Gpr[0]);
                Assert.Equal(2000ul, BitConverter.ToUInt64(Read(Start + 8, 8)));
            }

            // The first one was enough for the others.
            Assert.Equal(1, runner.Code.MovedSiteCount);
            Assert.Equal(1, faults);
        }
    }

    /// <summary>A game that has its heap there would otherwise fill the code memory with dropped translations.</summary>
    [NativeFact]
    public void AFunctionFullOfAccessesToTheRangeIsNotTranslatedForEachOfThem()
    {
        const int sites = 900;
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                for (var n = 0; n < sites; n++)
                {
                    a.mov(__byte_ptr[rdi + n], (byte)(n * 7));
                }

                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            Write(Start, new byte[sites]);
            using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, Range));
            for (var round = 0; round < 3; round++)
            {
                runner.State->Gpr[7] = Start;
                runner.State->Rip = GuestMemory.Code;
                Assert.Equal(GuestExit.StopAddress, runner.Run());
            }

            Assert.Equal(Enumerable.Range(0, sites).Select(static n => (byte)(n * 7)), Read(Start, sites));
            Assert.Equal(1, runner.Code.MovedSiteCount);
            Assert.InRange(runner.Code.RegionCount, 1, 3);
        }
    }

    /// <summary>Once that many instructions have met the range, new code does not wait to find out for itself.</summary>
    [NativeFact]
    public void CodeLooksFromTheStartOnceManyInstructionsHaveMetTheRange()
    {
        const int functions = RegionTranslator.ManyLookUps + 300;
        const int size = 16;
        lock (GuestMemory.Gate)
        {
            GuestMemory.CodeBytes.Clear();
            for (var n = 0; n < functions; n++)
            {
                var number = n;
                var address = GuestMemory.Code + (ulong)(n * size);
                var assembler = new Assembler(64);
                assembler.mov(__byte_ptr[rdi + number], (byte)(number * 7));
                assembler.ret();
                ControlFlowTests.AssembleAt(assembler, address).CopyTo(GuestMemory.CodeBytes[(n * size)..]);
            }

            Write(Start, new byte[functions]);
            using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, Range));
            for (var round = 0; round < 2; round++)
            {
                for (var n = 0; n < functions; n++)
                {
                    *(ulong*)GuestMemory.Data = GuestProgram.Stop;
                    runner.State->Gpr[4] = GuestMemory.Data;
                    runner.State->Gpr[7] = Start;
                    runner.State->Rip = GuestMemory.Code + (ulong)(n * size);
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                }
            }

            Assert.Equal(Enumerable.Range(0, functions).Select(static n => (byte)(n * 7)), Read(Start, functions));
            Assert.Equal(RegionTranslator.ManyLookUps, runner.Code.MovedSiteCount);
            Assert.Equal(functions + RegionTranslator.ManyLookUps, runner.Code.RegionCount);
        }
    }

    /// <summary>
    /// The stack hardly ever lies in the range, so its accesses do not look because others do. When it does after all,
    /// each of them finds out. An access through rbp may have looked before, if its region begins behind the instruction
    /// that makes rbp the frame pointer.
    /// </summary>
    [NativeFact]
    public void TheStackIsLookedForOnlyWhereItMeetsTheRange()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                a.mov(rbp, rsp);
                a.mov(rax, __qword_ptr[rdi]);
                a.mov(__qword_ptr[rsp + 8], rax);
                a.add(rax, __qword_ptr[rsp + 8]);
                a.add(rax, __qword_ptr[rbp + 8]);
                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, Range));
            Write(Start, BitConverter.GetBytes(0x1234ul));
            foreach (var (stack, sites) in new[] { (Ordinary + 0x100, 1), (Start + 0x100, 3), (Ordinary + 0x100, 3) })
            {
                for (var round = 0; round < 2; round++)
                {
                    Write(stack + 8, new byte[8]);
                    var state = runner.State;
                    state->Gpr[4] = stack;
                    state->Gpr[7] = Start;
                    state->Rip = GuestMemory.Code;
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                    Assert.Equal(0x369Cul, state->Gpr[0]);
                    Assert.Equal(0x1234ul, BitConverter.ToUInt64(Read(stack + 8, 8)));
                }

                Assert.Equal(sites, runner.Code.MovedSiteCount);
            }
        }
    }

    /// <summary>What looking cannot help ends the run, instead of faulting forever.</summary>
    [NativeTheory]
    [InlineData("a push")]
    [InlineData("over the end")]
    [InlineData("nothing mapped")]
    public void AnAccessThatCannotBeServedIsReported(string what)
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                if (what == "a push")
                {
                    a.push(rax);
                }
                else
                {
                    a.mov(rax, __qword_ptr[rdi]);
                }

                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = new SoleRunner(new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, Range));
            var state = runner.State;
            state->Gpr[4] = Start + 0x100;
            state->Gpr[7] = what == "over the end" ? End - 4 : Start + (AreaBytes * 2);
            state->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.MemoryFault, runner.Run());
            Assert.Equal(GuestMemory.Code, state->Rip);
            Assert.Equal(what switch
            {
                "a push" => Start + 0xF8,
                "over the end" => End + Offset,
                _ => Start + (AreaBytes * 2) + Offset,
            }, state->FaultAddress);
        }
    }

    [NativeFact]
    public void ThreadsMeetingAtFreshInstructionsLoseNothing()
    {
        const int threads = 8;
        const int rounds = 200;
        const int sites = 40;
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                for (var n = 0; n < sites; n++)
                {
                    a.@lock.inc(__dword_ptr[rdi + (n * 4)]);
                }

                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            Write(Start, new byte[sites * 4]);
            for (var round = 0; round < rounds; round++)
            {
                using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, Range);
                using var gate = new Barrier(threads);
                var exits = new GuestExit[threads];
                var workers = Enumerable.Range(0, threads).Select(n => new Thread(() =>
                {
                    using var runner = new GuestRunner(code);
                    runner.State->Gpr[7] = Start;
                    runner.State->Rip = GuestMemory.Code;
                    gate.SignalAndWait();
                    exits[n] = runner.Run();
                })).ToArray();
                Array.ForEach(workers, static worker => worker.Start());
                Array.ForEach(workers, static worker => worker.Join());
                Assert.All(exits, static exit => Assert.Equal(GuestExit.StopAddress, exit));
                Assert.InRange(code.MovedSiteCount, 1, threads);
            }

            Assert.All(MemoryMarshal.Cast<byte, int>(Read(Start, sites * 4)).ToArray(), static count => Assert.Equal(threads * rounds, count));
        }
    }

    [Theory]
    [InlineData(0x1000_0000_0000, 0x1000_0000_1000, 1ul << 45)]
    [InlineData(0x1000_0000_0000, 0x1000_0800_0000, 3ul << 44)]
    public void ARangeTranslatedCodeCannotLookForIsRefused(ulong start, ulong end, ulong offset) =>
        Assert.Throws<ArgumentException>(() => new MovedRange(start, end, offset));

    private static void Write(ulong guest, ReadOnlySpan<byte> bytes)
    {
        for (var n = 0; n < bytes.Length; n++)
        {
            *(byte*)Range.ToHost(guest + (ulong)n) = bytes[n];
        }
    }

    private static byte[] Read(ulong guest, int length)
    {
        var bytes = new byte[length];
        for (var n = 0; n < length; n++)
        {
            bytes[n] = *(byte*)Range.ToHost(guest + (ulong)n);
        }

        return bytes;
    }

    [LibraryImport("libSystem.B.dylib", SetLastError = true)]
    private static partial void* mmap(void* address, nuint length, int protection, int flags, int descriptor, long offset);
}
