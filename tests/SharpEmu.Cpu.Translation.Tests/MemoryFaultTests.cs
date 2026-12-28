// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Accesses to memory the guest cannot reach, and atomics that ARM64 alone cannot do.</summary>
public sealed unsafe partial class MemoryFaultTests
{
    private const int PageSize = 16384;
    private const uint Tracked = 0x8D5;

    /// <summary>A page that is mapped and one behind it that is not accessible.</summary>
    private sealed class Pages : IDisposable
    {
        public Pages()
        {
            Start = (byte*)NativeMemory.AlignedAlloc(PageSize * 2, PageSize);
            new Span<byte>(Start, PageSize * 2).Clear();
            Protect(0);
        }

        public byte* Start { get; }

        public ulong Closed => (ulong)Start + PageSize;

        public void Protect(int protection) => Assert.Equal(0, mprotect(Start + PageSize, PageSize, protection));

        public void Dispose()
        {
            Protect(3);
            NativeMemory.AlignedFree(Start);
        }
    }

    public static TheoryData<string> Stores => new()
    {
        "add", "sub", "adc", "sbb", "and", "or", "xor", "inc", "dec", "neg", "shl", "sar cl", "rol", "ror cl", "rcl", "rcr cl",
        "shld", "bts", "lock add", "xchg", "cmpxchg", "push", "movs", "vmovups", "mov", "load", "vector load",
        "movaps", "vmovdqa", "movsd",
    };

    /// <summary>
    /// A faulting instruction must leave the registers and flags as they were, name itself and the address, and give
    /// the usual result when it runs again.
    /// </summary>
    [NativeTheory]
    [MemberData(nameof(Stores))]
    public void AFaultLeavesTheStateFromBeforeTheInstruction(string name)
    {
        Action<Assembler> build = name switch
        {
            "add" => a => a.add(__dword_ptr[rdi], eax),
            "sub" => a => a.sub(__qword_ptr[rdi], 1),
            "adc" => a => a.adc(__dword_ptr[rdi], eax),
            "sbb" => a => a.sbb(__byte_ptr[rdi], al),
            "and" => a => a.and(__dword_ptr[rdi], eax),
            "or" => a => a.or(__word_ptr[rdi], ax),
            "xor" => a => a.xor(__qword_ptr[rdi], rax),
            "inc" => a => a.inc(__dword_ptr[rdi]),
            "dec" => a => a.dec(__byte_ptr[rdi]),
            "neg" => a => a.neg(__dword_ptr[rdi]),
            "shl" => a => a.shl(__dword_ptr[rdi], 3),
            "sar cl" => a => a.sar(__dword_ptr[rdi], cl),
            "rol" => a => a.rol(__word_ptr[rdi], 5),
            "ror cl" => a => a.ror(__byte_ptr[rdi], cl),
            "rcl" => a => a.rcl(__dword_ptr[rdi], 1),
            "rcr cl" => a => a.rcr(__qword_ptr[rdi], cl),
            "shld" => a => a.shld(__dword_ptr[rdi], eax, 7),
            "bts" => a => a.bts(__dword_ptr[rdi], 9),
            "lock add" => a => a.@lock.add(__dword_ptr[rdi], eax),
            "xchg" => a => a.xchg(__dword_ptr[rdi], eax),
            "cmpxchg" => a => a.@lock.cmpxchg(__dword_ptr[rdi], ecx),
            "push" => a => a.push(rax),
            "movs" => a => a.movsq(),
            "vmovups" => a => a.vmovups(__ymmword_ptr[rdi], ymm3),
            "mov" => a => a.mov(__byte_ptr[rdi], ah),
            "load" => a => a.add(rax, __qword_ptr[rdi]),
            "movaps" => a => a.movaps(__xmmword_ptr[rdi], xmm3),
            "vmovdqa" => a => a.vmovdqa(__ymmword_ptr[rdi], ymm3),
            "movsd" => a => a.movsd(__qword_ptr[rdi], xmm3),
            _ => a => a.vaddps(ymm3, ymm3, __ymmword_ptr[rdi]),
        };
        using var pages = new Pages();
        const int prefix = 3;
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                a.mov(rbx, rbx);
                build(a);
                a.nop();
            }).CopyTo(GuestMemory.CodeBytes);
            foreach (var ordering in Enum.GetValues<MemoryOrdering>())
            {
                foreach (var flags in new[] { 0u, Tracked, 1u, 0x8C4u })
                {
                    // Once with a readable page, so that a read-modify-write gets as far as its store.
                    foreach (var protection in new[] { 0, 1 })
                    {
                        if (protection == 1 && name is "load" or "vector load")
                        {
                            continue;
                        }

                        pages.Protect(3);
                        *(ulong*)pages.Closed = 0x8123_4567_89AB_CDEF;
                        var expected = Run(pages, ordering, flags, out var expectedMemory);
                        *(ulong*)pages.Closed = 0x8123_4567_89AB_CDEF;
                        pages.Protect(protection);
                        using var runner = Prepare(pages, ordering, flags);
                        var state = runner.State;
                        var before = *state;
                        Assert.Equal(GuestExit.MemoryFault, runner.Run());
                        Assert.Equal(GuestMemory.Code + prefix, state->Rip);
                        Assert.InRange(state->FaultAddress, pages.Closed - (name == "push" ? 8ul : 0), pages.Closed + 16);
                        Assert.Equal(name is "load" or "vector load" ? 0u : 1u, state->FaultIsWrite);
                        Assert.Equal(flags, state->Flags);
                        for (var n = 0; n < 16; n++)
                        {
                            Assert.Equal((n, before.Gpr[n]), (n, state->Gpr[n]));
                        }

                        pages.Protect(3);
                        Assert.Equal(GuestExit.StopAddress, runner.Run());
                        Assert.Equal(expected.Flags, state->Flags);
                        for (var n = 0; n < 16; n++)
                        {
                            Assert.Equal((n, expected.Gpr[n]), (n, state->Gpr[n]));
                        }

                        for (var n = 0; n < 32; n++)
                        {
                            Assert.Equal((n, expected.Lower[n], expected.Upper[n]), (n, state->Lower[n], state->Upper[n]));
                        }

                        Assert.Equal(expectedMemory, new ReadOnlySpan<byte>((void*)(pages.Closed - 32), 96).ToArray());
                    }
                }
            }
        }

        GuestState Run(Pages target, MemoryOrdering ordering, uint flags, out byte[] memory)
        {
            using var runner = Prepare(target, ordering, flags);
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            memory = new ReadOnlySpan<byte>((void*)(target.Closed - 32), 96).ToArray();
            return *runner.State;
        }

        SoleRunner Prepare(Pages target, MemoryOrdering ordering, uint flags)
        {
            var runner = GuestProgram.Runner(ordering);
            var state = runner.State;
            state->Rip = GuestMemory.Code;
            state->Flags = flags;
            state->Gpr[0] = 0x89AB_CDEF;
            state->Gpr[1] = 5;
            state->Gpr[4] = target.Closed + 8;
            state->Gpr[6] = (ulong)target.Start;
            state->Gpr[7] = target.Closed;
            for (var n = 0; n < 32; n++)
            {
                state->Lower[n] = state->Upper[n] = 0x3F80_0000_4000_0000;
            }

            return runner;
        }
    }

    /// <summary>
    /// A string instruction moves many elements at a time. When one of them faults, the registers must name that one,
    /// with everything before it done, and going on must finish the rest.
    /// </summary>
    [NativeTheory]
    [InlineData(1, true)]
    [InlineData(2, true)]
    [InlineData(4, true)]
    [InlineData(8, true)]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(4, false)]
    [InlineData(8, false)]
    public void AFaultInAStringInstructionNamesTheElement(int size, bool stores)
    {
        const int count = 100;
        using var pages = new Pages();
        var other = new byte[count * 8];
        new Random(size).NextBytes(other);
        lock (GuestMemory.Gate)
        fixed (byte* open = other)
        {
            ControlFlowTests.Assemble(a =>
            {
                var i = a.rep;
                switch (size)
                {
                    case 1: i.movsb(); break;
                    case 2: i.movsw(); break;
                    case 4: i.movsd(); break;
                    default: i.movsq(); break;
                }
            }).CopyTo(GuestMemory.CodeBytes);
            foreach (var before in new[] { 0, 1, 3, 4, 15, 16, 17, 33, 99 })
            {
                pages.Protect(3);
                new Span<byte>((void*)(pages.Closed - 1024), 2048).Fill(0x77);
                pages.Protect(0);
                var edge = pages.Closed - (ulong)(before * size);
                using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
                var state = runner.State;
                state->Rip = GuestMemory.Code;
                state->Flags = Tracked;
                state->Gpr[1] = count;
                state->Gpr[6] = stores ? (ulong)open : edge;
                state->Gpr[7] = stores ? edge : (ulong)open;
                Assert.Equal(GuestExit.MemoryFault, runner.Run());
                var done = (ulong)(before * size);
                Assert.Equal(GuestMemory.Code, state->Rip);
                Assert.Equal((pages.Closed, stores ? 1u : 0u), (state->FaultAddress, state->FaultIsWrite));
                Assert.Equal((ulong)(count - before), state->Gpr[1]);
                Assert.Equal((stores ? (ulong)open : edge) + done, state->Gpr[6]);
                Assert.Equal((stores ? edge : (ulong)open) + done, state->Gpr[7]);
                Assert.Equal(Tracked, state->Flags);
                pages.Protect(3);
                Assert.Equal(GuestExit.StopAddress, runner.Run());
                Assert.Equal(0ul, state->Gpr[1]);
                Assert.True(new ReadOnlySpan<byte>((void*)edge, count * size).SequenceEqual(new ReadOnlySpan<byte>(open, count * size)));
            }
        }
    }

    /// <summary>
    /// What the host does for the guest: copies of every size, before a page that is closed and across its start. The
    /// second kind reports the fault and changes nothing behind the copy, and works once the resolver opens the page.
    /// </summary>
    [NativeFact]
    public void CopiesForTheGuestReportTheirFaults()
    {
        using var pages = new Pages();
        var bytes = new byte[100];
        new Random(3).NextBytes(bytes);
        using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
        for (var size = 0; size <= bytes.Length; size++)
        {
            for (var beyond = 0; beyond <= Math.Min(size, 40); beyond++)
            {
                var address = pages.Closed - (ulong)(size - beyond);
                pages.Protect(3);
                new Span<byte>((void*)(pages.Closed - 128), 256).Fill(0x77);
                var isWhole = beyond == 0;

                // Closed, then opened by the resolver.
                foreach (var opens in new[] { false, true })
                {
                    pages.Protect(0);
                    runner.FaultResolver = opens ? (_, _) => { pages.Protect(3); return true; } : null;
                    runner.State->FaultAddress = 0;
                    Assert.Equal(isWhole || opens, runner.TryWrite(address, bytes.AsSpan(0, size)));
                    if (!isWhole && !opens)
                    {
                        Assert.InRange(runner.State->FaultAddress, pages.Closed, pages.Closed + (ulong)beyond);
                        Assert.Equal(1u, runner.State->FaultIsWrite);
                    }
                }

                pages.Protect(3);
                Assert.True(new ReadOnlySpan<byte>((void*)address, size).SequenceEqual(bytes.AsSpan(0, size)));
                Assert.Equal(0x77, *(byte*)(address - 1));
                Assert.Equal(0x77, *(byte*)(address + (ulong)size));

                foreach (var opens in new[] { false, true })
                {
                    var read = new byte[size];
                    pages.Protect(0);
                    runner.FaultResolver = opens ? (_, _) => { pages.Protect(1); return true; } : null;
                    Assert.Equal(isWhole || opens, runner.TryRead(address, read));
                    if (isWhole || opens)
                    {
                        Assert.Equal(bytes.AsSpan(0, size).ToArray(), read);
                    }
                    else
                    {
                        Assert.Equal(0u, runner.State->FaultIsWrite);
                    }
                }
            }
        }
    }

    /// <summary>What page tracking and lazy mapping need: open the page and carry on as if nothing had happened.</summary>
    [NativeFact]
    public void AResolvedFaultGoesUnnoticed()
    {
        using var pages = new Pages();
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                var loop = a.CreateLabel();
                a.mov(edx, __dword_ptr[rdi]);
                a.Label(ref loop);
                a.add(__dword_ptr[rdi], ecx);
                a.adc(rax, 1);
                a.dec(ecx);
                a.jnz(loop);
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            var faults = new List<(ulong, bool)>();
            runner.FaultResolver = (address, write) =>
            {
                faults.Add((address, write));

                // As a tracker does: first readable, then writable.
                pages.Protect(write ? 3 : 1);
                GC.Collect();
                return true;
            };
            state->Rip = GuestMemory.Code;
            state->Gpr[7] = pages.Closed + 100;
            state->Gpr[1] = 1000;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(new List<(ulong, bool)> { (pages.Closed + 100, false), (pages.Closed + 100, true) }, faults);
            Assert.Equal(500_500u, *(uint*)(pages.Closed + 100));
            Assert.Equal(1000ul, state->Gpr[0]);
        }
    }

    public static TheoryData<string> AccessesByOthers => new() { "load", "managed code", "split atomic", "read, modify, write" };

    /// <summary>
    /// A resolver is ordinary managed code, with exceptions of its own, whoever made the access: translated code, the copy
    /// for an instruction in managed code, or the handler for atomics that ARM64 cannot do.
    /// </summary>
    [NativeTheory]
    [MemberData(nameof(AccessesByOthers))]
    public void AResolverCanCatchAnExceptionOfItsOwn(string access)
    {
        Action<Assembler> build = access switch
        {
            "load" => a => a.mov(rax, __qword_ptr[rdi]),
            "managed code" => a => a.fld(__qword_ptr[rdi]),
            "split atomic" => a => a.@lock.add(__qword_ptr[rdi - 4], rax),
            _ => a => a.add(__qword_ptr[rdi], rax),
        };
        using var pages = new Pages();
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(build).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
            var asked = new List<(ulong, bool)>();
            var caught = 0;
            runner.FaultResolver = (address, isWrite) =>
            {
                asked.Add((address, isWrite));
                try
                {
                    LengthOf(null!);
                }
                catch (NullReferenceException)
                {
                    caught++;
                }

                GC.Collect();
                pages.Protect(3);
                return true;
            };
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[7] = pages.Closed;
            Assert.Equal(GuestExit.StopAddress, runner.Run());

            // x86 calls an access that reads and writes a write.
            Assert.Equal([(pages.Closed, access is "split atomic" or "read, modify, write")], asked);
            Assert.Equal(1, caught);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int LengthOf(string text) => text.Length;

    /// <summary>A thread that has run guest code must still get exceptions for its own mistakes.</summary>
    [NativeFact]
    public void ManagedCodeStillGetsItsExceptions()
    {
        using var pages = new Pages();
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => a.mov(eax, __dword_ptr[rdi])).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            for (var n = 0; n < 3; n++)
            {
                runner.State->Rip = GuestMemory.Code;
                runner.State->Gpr[7] = pages.Closed;
                Assert.Equal(GuestExit.MemoryFault, runner.Run());
                Assert.Throws<NullReferenceException>(() => LengthOf(null!));
            }
        }
    }

    private static readonly (string Name, int Bytes, Action<Assembler> Build)[] Atomics =
    [
        ("lock add word", 2, a => a.@lock.add(__word_ptr[rdi], ax)),
        ("lock add", 4, a => a.@lock.add(__dword_ptr[rdi], eax)),
        ("lock sub", 8, a => a.@lock.sub(__qword_ptr[rdi], rax)),
        ("lock and", 8, a => a.@lock.and(__qword_ptr[rdi], rax)),
        ("lock or", 4, a => a.@lock.or(__dword_ptr[rdi], eax)),
        ("lock xor", 8, a => a.@lock.xor(__qword_ptr[rdi], rax)),
        ("lock neg", 8, a => a.@lock.neg(__qword_ptr[rdi])),
        ("lock adc", 8, a => a.@lock.adc(__qword_ptr[rdi], rax)),
        ("xadd", 8, a => a.@lock.xadd(__qword_ptr[rdi], rax)),
        ("xchg", 8, a => a.xchg(__qword_ptr[rdi], rax)),
        ("cmpxchg", 4, a => a.@lock.cmpxchg(__dword_ptr[rdi], ecx)),
        ("cmpxchg wide", 8, a => a.@lock.cmpxchg(__qword_ptr[rdi], rcx)),
        ("cmpxchg8b", 8, a => a.@lock.cmpxchg8b(__qword_ptr[rdi])),
    ];

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void OneOddAnswerOfRosettaIsOutvoted(int odd)
    {
        var answers = Enumerable.Range(0, 3).Select(n => new Machine { Flags = n == odd ? 0x844u : 0x850 }).ToArray();
        Assert.Equal(0x850u, RosettaOracle.Majority(answers[0], answers[1], answers[2])?.Flags);
    }

    [Fact]
    public void ThreeDifferentAnswersOfRosettaHaveNoMajority()
    {
        static Machine Answer(byte value)
        {
            var machine = new Machine();
            machine.Data[100] = value;
            return machine;
        }

        Assert.Null(RosettaOracle.Majority(Answer(1), Answer(2), Answer(3)));
    }

    /// <summary>getpid: no two processes agree on it. The program before it stays out of the dispute.</summary>
    [OracleFact]
    public void AProgramRosettaNeverRunsTheSameWayIsRefusedByItsNumber()
    {
        var nothing = GuestProgram.WithExit([0x90]);
        var process = GuestProgram.WithExit([0xB8, 0x14, 0x00, 0x00, 0x02, 0x0F, 0x05]);
        var refusal = Assert.Throws<InvalidOperationException>(() => RosettaOracle.Run([(nothing, new Machine()), (process, new Machine())]));
        Assert.Contains("case 1", refusal.Message, StringComparison.Ordinal);
    }

    /// <summary>x86 allows an atomic at any address.</summary>
    [OracleFact]
    public void AtomicsAcrossSixteenBytesMatchRosetta()
    {
        var random = new Random(5);
        var cases = new List<(byte[] Code, Machine Before)>();
        var names = new List<string>();
        foreach (var (name, bytes, build) in Atomics)
        {
            for (var offset = 16 - bytes; offset <= 16; offset++)
            {
                for (var n = 0; n < 6; n++)
                {
                    var before = ControlFlowTests.Start((7, GuestMemory.Data + 64 + (ulong)offset), (0, (ulong)random.NextInt64()),
                        (1, (ulong)random.NextInt64()), (3, (ulong)random.NextInt64()), (2, (ulong)random.NextInt64()));
                    before.Flags = (uint)random.Next() & Tracked;
                    if (name == "cmpxchg")
                    {
                        // Rosetta clears the upper half even where eax is not written.
                        before.Gpr[0] = (uint)before.Gpr[0];
                    }

                    random.NextBytes(before.Data);
                    if (n % 3 != 0)
                    {
                        // Equal in full, or in the part before the boundary only.
                        BitConverter.TryWriteBytes(before.Data.AsSpan(64 + offset), name == "cmpxchg8b" ? (uint)before.Gpr[0] | before.Gpr[2] << 32 : before.Gpr[0]);
                        before.Data[64 + offset + bytes - 1] ^= (byte)(n % 3 - 1);
                    }

                    cases.Add((ControlFlowTests.Assemble(build), before));
                    names.Add($"{name} at {offset}, case {n}");
                }
            }
        }

        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            var already = GuestFaults.Current->SplitAtomics;
            for (var n = 0; n < cases.Count; n++)
            {
                var (after, exit) = GuestProgram.Translate(cases[n].Code, cases[n].Before, MemoryOrdering.Hardware);
                Assert.Equal((names[n], GuestExit.StopAddress), (names[n], exit));
                Assert.True(expected[n].Gpr.AsSpan().SequenceEqual(after.Gpr), names[n]);
                Assert.True(expected[n].Data.AsSpan().SequenceEqual(after.Data), names[n]);

                // x86 leaves AF undefined after and, or and xor. Rosetta has cmpxchg's flags the wrong way round,
                // except for ZF.
                var defined = names[n].Split(' ') switch
                {
                    ["lock", "and" or "or" or "xor", ..] => Tracked & ~0x10u,
                    ["cmpxchg", ..] => 0x40u,
                    _ => Tracked,
                };
                Assert.Equal((names[n], expected[n].Flags & defined), (names[n], after.Flags & defined));
            }

            Assert.True(GuestFaults.Current->SplitAtomics > already + 200);
        }
    }

    /// <summary>
    /// Three threads change a counter across the boundary while a fourth changes the bytes on both sides of it.
    /// </summary>
    [NativeFact]
    public void AtomicsAcrossSixteenBytesLoseNothing()
    {
        const int rounds = 20_000;
        var memory = (byte*)NativeMemory.AlignedAlloc(64, 64);
        new Span<byte>(memory, 64).Clear();
        try
        {
            lock (GuestMemory.Gate)
            {
                var split = Loop(0, a => a.@lock.add(__qword_ptr[rdi + 12], rax));
                var swap = Loop(split, a =>
                {
                    var again = a.CreateLabel();
                    a.mov(rax, __qword_ptr[rdi + 12]);
                    a.Label(ref again);
                    a.lea(rdx, __[rax + 0x0001_0001]);
                    a.@lock.cmpxchg(__qword_ptr[rdi + 12], rdx);
                    a.jne(again);
                });
                Loop(swap, a =>
                {
                    a.@lock.inc(__dword_ptr[rdi + 8]);
                    a.@lock.inc(__dword_ptr[rdi + 20]);
                });
                var exits = new GuestExit[4];
                var threads = Enumerable.Range(0, 4).Select(n => new Thread(() =>
                {
                    using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
                    runner.State->Rip = GuestMemory.Code + (n < 2 ? 0 : n == 2 ? split : swap);
                    runner.State->Gpr[7] = (ulong)memory;
                    runner.State->Gpr[0] = 0x0001_0001;
                    runner.State->Gpr[1] = rounds;
                    exits[n] = runner.Run();
                })).ToArray();
                foreach (var thread in threads)
                {
                    thread.Start();
                }

                foreach (var thread in threads)
                {
                    thread.Join();
                }

                Assert.All(exits, exit => Assert.Equal(GuestExit.StopAddress, exit));
                Assert.Equal(3ul * rounds * 0x0001_0001, *(ulong*)(memory + 12));
                Assert.Equal((uint)rounds, *(uint*)(memory + 8));
                Assert.Equal((uint)rounds, *(uint*)(memory + 20));
            }
        }
        finally
        {
            NativeMemory.AlignedFree(memory);
        }

        static uint Loop(uint at, Action<Assembler> body)
        {
            var a = new Assembler(64);
            var loop = a.CreateLabel();
            a.Label(ref loop);
            body(a);
            a.dec(rcx);
            a.jnz(loop);
            var bytes = ControlFlowTests.AssembleAt(a, GuestMemory.Code + at);
            bytes.CopyTo(GuestMemory.CodeBytes[(int)at..]);
            return at + (((uint)bytes.Length + 63) & ~63u);
        }
    }

    /// <summary>The second half may lie on a page that is closed: opened on request, or the instruction has not happened.</summary>
    [NativeFact]
    public void AnAtomicAcrossTwoPagesFaultsAsAWhole()
    {
        using var pages = new Pages();
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => a.@lock.add(__qword_ptr[rdi], rax)).CopyTo(GuestMemory.CodeBytes);
            foreach (var opens in new[] { false, true })
            {
                pages.Protect(3);
                *(ulong*)(pages.Closed - 4) = 0x1_FFFF_FFFF;
                pages.Protect(0);
                using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
                var state = runner.State;
                state->Rip = GuestMemory.Code;
                state->Gpr[0] = 2;
                state->Gpr[7] = pages.Closed - 4;
                runner.FaultResolver = (_, _) =>
                {
                    if (opens)
                    {
                        pages.Protect(3);
                    }

                    return opens;
                };
                Assert.Equal(opens ? GuestExit.StopAddress : GuestExit.MemoryFault, runner.Run());
                if (!opens)
                {
                    Assert.Equal(GuestMemory.Code, state->Rip);
                    Assert.InRange(state->FaultAddress, pages.Closed, pages.Closed + 15);
                    pages.Protect(3);
                }

                Assert.Equal(opens ? 0x2_0000_0001ul : 0x1_FFFF_FFFFul, *(ulong*)(pages.Closed - 4));
            }
        }
    }

    /// <summary>To x86 it begins at its operand and is a write, although ARM64 first reads the 16 bytes around that.</summary>
    [NativeFact]
    public void AnAtomicAcrossTwoPagesNamesItsOperand()
    {
        using var pages = new Pages();
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => a.@lock.add(__qword_ptr[rdi], rax)).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            Assert.Equal(0, mprotect(pages.Start, PageSize, 0));
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[7] = pages.Closed - 4;
            var exit = runner.Run();
            Assert.Equal(0, mprotect(pages.Start, PageSize, 3));
            Assert.Equal((GuestExit.MemoryFault, pages.Closed - 4, 1u), (exit, runner.State->FaultAddress, runner.State->FaultIsWrite));
        }
    }

    /// <summary>One thread's atomic waits for its page. Another thread's, on other memory, has to go on, as the page may depend on it.</summary>
    [NativeFact]
    public void AnAtomicAcrossSixteenBytesDoesNotWaitForTheResolverOfAnother()
    {
        using var pages = new Pages();
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => a.@lock.add(__qword_ptr[rdi], rax)).CopyTo(GuestMemory.CodeBytes);
            using var inside = new ManualResetEventSlim();
            var exit = GuestExit.NeedsTranslation;
            var other = new Thread(() =>
            {
                using var second = GuestProgram.Runner(MemoryOrdering.Barriers);
                second.State->Rip = GuestMemory.Code;
                second.State->Gpr[7] = (ulong)pages.Start + 12;
                second.State->Gpr[0] = 3;
                inside.Wait();
                exit = second.Run();
            });
            other.Start();
            var hasFinished = false;
            using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
            runner.FaultResolver = (_, _) =>
            {
                inside.Set();
                hasFinished = other.Join(TimeSpan.FromSeconds(20));
                pages.Protect(3);
                return true;
            };
            runner.State->Rip = GuestMemory.Code;
            runner.State->Gpr[7] = pages.Closed - 4;
            runner.State->Gpr[0] = 1;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            other.Join();
            Assert.True(hasFinished);
            Assert.Equal((GuestExit.StopAddress, 3ul, 1ul), (exit, *(ulong*)(pages.Start + 12), *(ulong*)(pages.Closed - 4)));
        }
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mprotect(void* address, nuint length, int protection);
}
