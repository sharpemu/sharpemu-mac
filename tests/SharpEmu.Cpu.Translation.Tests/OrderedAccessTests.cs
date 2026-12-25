// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>
/// Accesses that keep the x86 order by themselves. ARM64 refuses them across a 16-byte boundary, which x86 code may cross
/// at any time.
/// </summary>
public sealed unsafe class OrderedAccessTests
{
    private const int Middle = 512;

    public static TheoryData<string, int> Accesses => new()
    {
        { "load", 8 }, { "load", 4 }, { "load", 2 }, { "load", 1 }, { "sign-extending load", 4 }, { "store", 8 }, { "store", 4 },
        { "store", 2 }, { "store", 1 }, { "add to memory", 8 }, { "add to memory", 2 }, { "scalar load", 8 },
        { "scalar load", 4 }, { "scalar store", 8 }, { "scalar store", 4 }, { "push", 8 }, { "pop", 8 }, { "call and return", 8 },
        { "leave", 8 }, { "far offset", 8 }, { "vector load", 16 }, { "vector load", 32 }, { "vector operand", 16 },
        { "vector store", 16 }, { "vector store", 32 }, { "far vectors", 32 },
    };

    private static void Write(Assembler a, string access, int size)
    {
        switch (access)
        {
            case "load":
                _ = size switch
                {
                    8 => Do(() => a.mov(rax, __qword_ptr[rsi])),
                    4 => Do(() => a.mov(eax, __dword_ptr[rsi])),
                    2 => Do(() => a.mov(ax, __word_ptr[rsi])),
                    _ => Do(() => a.mov(al, __byte_ptr[rsi])),
                };
                break;
            case "sign-extending load": a.movsxd(rax, __dword_ptr[rsi]); break;
            case "store":
                _ = size switch
                {
                    8 => Do(() => a.mov(__qword_ptr[rsi], rdx)),
                    4 => Do(() => a.mov(__dword_ptr[rsi], edx)),
                    2 => Do(() => a.mov(__word_ptr[rsi], dx)),
                    _ => Do(() => a.mov(__byte_ptr[rsi], dl)),
                };
                break;
            case "add to memory" when size == 8: a.add(__qword_ptr[rsi], rdx); break;
            case "add to memory": a.add(__word_ptr[rsi], dx); break;
            case "scalar load" when size == 8: a.movsd(xmm3, __qword_ptr[rsi]); break;
            case "scalar load": a.movss(xmm3, __dword_ptr[rsi]); break;
            case "scalar store" when size == 8: a.movsd(__qword_ptr[rsi], xmm1); break;
            case "scalar store": a.movss(__dword_ptr[rsi], xmm1); break;
            case "vector load" when size == 16: a.movups(xmm3, __xmmword_ptr[rsi]); break;
            case "vector load": a.vmovdqu(ymm9, __ymmword_ptr[rsi]); break;
            case "vector operand": a.vpaddd(xmm3, xmm5, __xmmword_ptr[rsi]); break;
            case "vector store" when size == 16: a.movdqu(__xmmword_ptr[rsi], xmm1); break;
            case "vector store": a.vmovups(__ymmword_ptr[rsi], ymm10); break;
            case "far vectors": a.vmovups(ymm2, __ymmword_ptr[rsi + 1024]); a.vmovups(__ymmword_ptr[rsi + 240], ymm2); break;
            case "push": a.lea(rsp, __[rsi + 8]); a.push(rdx); a.mov(rcx, rsp); break;
            case "pop": a.mov(rsp, rsi); a.pop(rax); a.mov(rcx, rsp); break;
            case "leave": a.mov(rbp, rsi); a.leave(); a.mov(rcx, rsp); break;
            case "far offset": a.mov(rax, __qword_ptr[rsi + 1024]); a.mov(__qword_ptr[rsi - 400], rax); break;
            case "call and return":
            {
                var (function, after) = (a.CreateLabel(), a.CreateLabel());
                a.lea(rsp, __[rsi + 8]);
                a.call(function);
                a.jmp(after);
                a.Label(ref function);
                a.add(rax, 7);
                a.ret();
                a.Label(ref after);
                a.nop();
                break;
            }

            default: throw new ArgumentOutOfRangeException(nameof(access));
        }

        static bool Do(Action write)
        {
            write();
            return true;
        }
    }

    /// <summary>
    /// The same result at every distance from a boundary. Instructions that cross one take detours at first, and none once
    /// their region has been translated again.
    /// </summary>
    [NativeTheory]
    [MemberData(nameof(Accesses))]
    public void AnAccessWorksAtEveryAddress(string access, int size)
    {
        // The exit reads its target behind the code. Its address never changes, so where that crosses a boundary it is no news.
        var code = ControlFlowTests.Assemble(a => Write(a, access, size));
        var plain = new List<Machine>();
        lock (GuestMemory.Gate)
        {
            foreach (var ordering in new[] { MemoryOrdering.Hardware, MemoryOrdering.Barriers })
            {
                code.CopyTo(GuestMemory.CodeBytes);
                using var runner = GuestProgram.Runner(ordering);
                for (var offset = 0; offset < 32; offset++)
                {
                    // A vector is accessed by parts of 8 bytes.
                    var crosses = size > 8 ? offset % 8 != 0 : (offset & 15) + size > 16;
                    var known = runner.Code.SplitSiteCount;
                    var before = Start(offset);
                    var (after, exit) = GuestProgram.Run(runner, before);
                    Assert.Equal(GuestExit.StopAddress, exit);
                    if (ordering == MemoryOrdering.Hardware)
                    {
                        plain.Add(after);
                        Assert.Equal(0, runner.Code.SplitSiteCount);
                        continue;
                    }

                    Assert.Equal(plain[offset].Gpr, after.Gpr);
                    Assert.Equal(plain[offset].Data, after.Data);
                    Assert.Equal(plain[offset].Flags, after.Flags);
                    Assert.Equal(plain[offset].Ymm, after.Ymm);
                    if (!crosses)
                    {
                        Assert.Equal(known, runner.Code.SplitSiteCount);
                    }
                }

                if (ordering == MemoryOrdering.Barriers)
                {
                    var sites = size == 1 ? 0 : access is "call and return" or "far offset" or "far vectors" ? 2 : 1;
                    Assert.Equal(sites, runner.Code.SplitSiteCount);
                    Assert.Equal(sites == 0, runner.Code.CrossingCount == 0);
                    var taken = -1L;
                    for (var round = 0; taken != runner.Code.CrossingCount; round++)
                    {
                        Assert.True(round < 20, "the detours do not end");
                        taken = runner.Code.CrossingCount;
                        for (var offset = 0; offset < 32; offset++)
                        {
                            Assert.Equal(plain[offset].Gpr, GuestProgram.Run(runner, Start(offset)).After.Gpr);
                        }
                    }

                    // The instruction, what is behind it, and the exit; each again after the limit.
                    Assert.InRange(runner.Code.RegionCount, 1, 12);
                }
            }
        }

        static Machine Start(int offset)
        {
            var before = ControlFlowTests.Start((0, 0x1111_2222_3333_4444), (2, 0x9ABC_DEF0_8765_4321), (6, GuestMemory.Data + Middle + (ulong)offset));
            new Random(5).NextBytes(before.Data);
            new Random(6).NextBytes(before.Ymm);
            return before;
        }
    }

    /// <summary>
    /// What movaps and its like write appears at once, also in the exclusive form that orders it, and a vector load of any
    /// kind sees no store of 16 bytes in part. Lock-free code swaps a pointer and its counter like that.
    /// </summary>
    [NativeTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnAlignedStoreOf16BytesIsNeverSeenInPart(bool isLocked)
    {
        const int Rounds = 2_000_000;
        const int Stop = 64;
        var writer = new Assembler(64);
        var again = writer.CreateLabel();
        writer.Label(ref again);
        if (isLocked)
        {
            // [rdi] becomes its own inverse.
            writer.mov(rax, __qword_ptr[rdi]);
            writer.mov(rdx, rax);
            writer.mov(rbx, rax);
            writer.not(rbx);
            writer.mov(rcx, rbx);
            writer.@lock.cmpxchg16b(__xmmword_ptr[rdi]);
        }
        else
        {
            writer.movaps(__xmmword_ptr[rdi], xmm0);
            writer.vmovdqa(__xmmword_ptr[rdi], xmm1);
        }

        writer.cmp(__dword_ptr[rdi + Stop], 0);
        writer.je(again);

        var reader = new Assembler(64);
        var next = reader.CreateLabel();
        reader.Label(ref next);
        foreach (var load in new Action[] { () => reader.movups(xmm2, __xmmword_ptr[rdi]), () => reader.vpor(xmm2, xmm3, __xmmword_ptr[rdi]) })
        {
            load();
            reader.movq(rax, xmm2);
            reader.pextrq(rbx, xmm2, 1);
            reader.xor(rax, rbx);
            reader.or(r8, rax);
            reader.add(r9, rbx);
        }

        reader.dec(rsi);
        reader.jnz(next);

        const int Second = 1024;
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.AssembleAt(writer, GuestMemory.Code).CopyTo(GuestMemory.CodeBytes);
            ControlFlowTests.AssembleAt(reader, GuestMemory.Code + Second).CopyTo(GuestMemory.CodeBytes[Second..]);
            GuestMemory.DataBytes.Clear();
            using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops);
            var written = GuestExit.StopAddress;
            var writes = new Thread(() =>
            {
                using var runner = new GuestRunner(code);
                Start(runner, 0);
                written = runner.Run();
            });
            writes.Start();

            // Both threads have to run at once for this to say anything, which a busy machine may not grant at first.
            var (torn, sum) = (0ul, 0ul);
            using (var runner = new GuestRunner(code))
            {
                for (var tries = 0; tries < 100 && sum == 0 && torn == 0; tries++)
                {
                    Start(runner, Second);
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                    (torn, sum) = (runner.State->Gpr[8], runner.State->Gpr[9]);
                }
            }

            Volatile.Write(ref *(int*)(GuestMemory.Data + Stop), 1);
            writes.Join();
            Assert.Equal(GuestExit.StopAddress, written);
            Assert.Equal(0ul, torn);
            Assert.NotEqual(0ul, sum);
            Assert.Equal(0, code.SplitSiteCount);
        }

        static void Start(GuestRunner runner, ulong entry)
        {
            var state = runner.State;
            state->Rip = GuestMemory.Code + entry;
            state->Gpr[6] = Rounds;
            state->Gpr[7] = GuestMemory.Data;
            (state->Gpr[8], state->Gpr[9]) = (0, 0);
            (state->Lower[2], state->Lower[3]) = (ulong.MaxValue, ulong.MaxValue);
        }
    }

    /// <summary>
    /// A vector store whose second part crosses a boundary has written its first part when that is noticed. It must not
    /// write it again, or a flag comes back that another thread has cleared in the meantime. So a thread that meets the
    /// limit of detours, or a region that another thread has dropped, still goes on behind its access.
    /// </summary>
    [NativeTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStoreInPartsWritesEachOfThemOnce(bool isDropped)
    {
        const int Messages = 60;
        const int Second = 1024;
        const ulong Flag = GuestMemory.Data + 4;
        var writer = new Assembler(64);
        var wait = writer.CreateLabel();
        writer.Label(ref wait);
        writer.cmp(__dword_ptr[rdi], 0);
        writer.jne(wait);
        writer.movups(__xmmword_ptr[rdi], xmm0);
        writer.dec(rsi);
        writer.jnz(wait);
        var reader = new Assembler(64);
        var again = reader.CreateLabel();
        reader.Label(ref again);
        reader.cmp(__dword_ptr[rdi], 0);
        reader.je(again);
        reader.mov(__dword_ptr[rdi], 0);
        reader.dec(rsi);
        reader.jnz(again);
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.AssembleAt(writer, GuestMemory.Code).CopyTo(GuestMemory.CodeBytes);
            ControlFlowTests.AssembleAt(reader, GuestMemory.Code + Second).CopyTo(GuestMemory.CodeBytes[Second..]);
            for (var round = 0; round < 20; round++)
            {
                GuestMemory.DataBytes.Clear();
                using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops);
                var running = 2;
                var threads = new ulong[] { 0, Second }.Select(entry => new Thread(() =>
                {
                    using var runner = new GuestRunner(code);
                    runner.State->Rip = GuestMemory.Code + entry;
                    runner.State->Gpr[6] = Messages;
                    runner.State->Gpr[7] = Flag;
                    runner.State->Lower[0] = 1;
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                    Interlocked.Decrement(ref running);
                })).ToArray();
                Array.ForEach(threads, thread => thread.Start());
                while (isDropped && Volatile.Read(ref running) > 0)
                {
                    code.Invalidate(GuestMemory.Code, 1);
                }

                Array.ForEach(threads, thread => thread.Join());
                Assert.Equal(0u, *(uint*)Flag);
                Assert.True(code.CrossingCount > 0);
            }
        }
    }

    /// <summary>
    /// 8 bytes that do not cross a boundary are written at once, as on x86, also by an instruction that has crossed one before.
    /// </summary>
    [NativeFact]
    public void AStoreThatCrossedABoundaryIsStillWholeElsewhere()
    {
        const int Second = 1024;
        const ulong Inside = GuestMemory.Data + 4;
        const int Stop = 64;
        var writer = new Assembler(64);
        var again = writer.CreateLabel();
        writer.Label(ref again);
        writer.mov(__qword_ptr[rdi], r8);
        writer.mov(__qword_ptr[rdi], r9);
        writer.cmp(__dword_ptr[rbx], 0);
        writer.je(again);
        var reader = new Assembler(64);
        var next = reader.CreateLabel();
        reader.Label(ref next);
        reader.mov(rax, __qword_ptr[rdi]);
        reader.mov(rdx, rax);
        reader.shr(rdx, 32);
        reader.xor(eax, edx);
        reader.or(r10d, eax);
        reader.add(r11, rdx);
        reader.dec(rsi);
        reader.jnz(next);
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.AssembleAt(writer, GuestMemory.Code).CopyTo(GuestMemory.CodeBytes);
            ControlFlowTests.AssembleAt(reader, GuestMemory.Code + Second).CopyTo(GuestMemory.CodeBytes[Second..]);
            GuestMemory.DataBytes.Clear();
            using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops);
            using (var runner = new GuestRunner(code))
            {
                // Often enough to have the region translated again.
                *(int*)(GuestMemory.Data + Stop) = 1;
                for (var n = 0; n < 40; n++)
                {
                    Start(runner, 0, GuestMemory.Data + 12);
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                }

                Assert.Equal(2, code.SplitSiteCount);
                *(int*)(GuestMemory.Data + Stop) = 0;
            }

            var writes = new Thread(() =>
            {
                using var runner = new GuestRunner(code);
                Start(runner, 0, Inside);
                Assert.Equal(GuestExit.StopAddress, runner.Run());
            });
            writes.Start();
            var (torn, sum) = (0ul, 0ul);
            using (var runner = new GuestRunner(code))
            {
                for (var tries = 0; tries < 100 && sum == 0 && torn == 0; tries++)
                {
                    Start(runner, Second, Inside);
                    Assert.Equal(GuestExit.StopAddress, runner.Run());
                    (torn, sum) = (runner.State->Gpr[10], runner.State->Gpr[11]);
                }
            }

            Volatile.Write(ref *(int*)(GuestMemory.Data + Stop), 1);
            writes.Join();
            Assert.Equal(0ul, torn);
            Assert.NotEqual(0ul, sum);
        }

        static void Start(GuestRunner runner, ulong entry, ulong address)
        {
            var state = runner.State;
            state->Rip = GuestMemory.Code + entry;
            state->Gpr[3] = GuestMemory.Data + Stop;
            state->Gpr[6] = 2_000_000;
            state->Gpr[7] = address;
            (state->Gpr[8], state->Gpr[9]) = (0, ulong.MaxValue);
            (state->Gpr[10], state->Gpr[11]) = (0, 0);
        }
    }

    /// <summary>A detour has to be in reach of a branch. Where it is not, the region is translated again.</summary>
    [NativeFact]
    public void AnAccessWorksWhereNoDetourIsInReach()
    {
        var code = ControlFlowTests.Assemble(a => Write(a, "load", 8));
        lock (GuestMemory.Gate)
        {
            code.CopyTo(GuestMemory.CodeBytes);
            using var runner = new SoleRunner(
                new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops, default, 300 << 20, true));
            var before = ControlFlowTests.Start((6, GuestMemory.Data + Middle));
            new Random(5).NextBytes(before.Data);
            _ = GuestProgram.Run(runner, before);
            runner.Code.Memory.Skip(130 << 20);
            var regions = runner.Code.RegionCount;
            before.Gpr[6] += 13;
            var (after, exit) = GuestProgram.Run(runner, before);
            Assert.Equal(GuestExit.StopAddress, exit);
            Assert.Equal(BitConverter.ToUInt64(before.Data, Middle + 13), after.Gpr[0]);
            Assert.True(runner.Code.RegionCount > regions);
        }
    }

    /// <summary>
    /// Threads that all meet the boundary at the same moment, in a region that is dropped again and again while they do.
    /// </summary>
    [NativeFact]
    public void DetoursAreMadeWhileOtherThreadsRunTheCode()
    {
        var program = ControlFlowTests.Assemble(a =>
        {
            var again = a.CreateLabel();
            a.Label(ref again);
            // Each round moves on by a byte, so the same instructions cross and do not cross.
            a.mov(rax, __qword_ptr[rsi]);
            a.add(rdx, rax);
            a.mov(__qword_ptr[rdi], rdx);
            a.mov(ebx, __dword_ptr[rsi + 5]);
            a.add(rdx, rbx);
            a.inc(rsi);
            a.inc(rdi);
            a.dec(rcx);
            a.jnz(again);
        });
        const int Rounds = 32;
        lock (GuestMemory.Gate)
        {
            program.CopyTo(GuestMemory.CodeBytes);
            using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops);
            var source = new Span<byte>((byte*)GuestMemory.Data, 64);
            new Random(9).NextBytes(source);
            var want = 0ul;
            for (var n = 0; n < Rounds; n++)
            {
                want += BitConverter.ToUInt64(source[n..]);
                want += BitConverter.ToUInt32(source[(n + 5)..]);
            }

            var running = 4;
            var threads = Enumerable.Range(0, running).Select(number => Task.Factory.StartNew(() =>
            {
                using var runner = new GuestRunner(code);
                var wrong = 0;
                for (var run = 0; run < 3000; run++)
                {
                    var state = runner.State;
                    state->Gpr[1] = Rounds;
                    state->Gpr[2] = 0;
                    state->Gpr[6] = GuestMemory.Data;
                    state->Gpr[7] = GuestMemory.Data + 256 + ((ulong)number * 64);
                    state->Rip = GuestMemory.Code;
                    wrong += runner.Run() == GuestExit.StopAddress && state->Gpr[2] == want ? 0 : 1;
                }

                Interlocked.Decrement(ref running);
                return wrong;
            }, TaskCreationOptions.LongRunning)).ToArray();
            while (Volatile.Read(ref running) > 0)
            {
                code.Invalidate(GuestMemory.Code, 1);
                Thread.Sleep(1);
            }

            Task.WaitAll(threads);
            Assert.All(threads, thread => Assert.Equal(0, thread.Result));
            Assert.Equal(3, code.SplitSiteCount);
        }
    }
}
