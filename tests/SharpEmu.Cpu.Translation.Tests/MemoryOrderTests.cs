// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Iced.Intel;
using Xunit;
using Xunit.Abstractions;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>
/// Two guest threads race on two variables, many times. Each pattern has an outcome x86 forbids and ARM64
/// allows for plain accesses.
/// </summary>
public sealed unsafe class MemoryOrderTests(ITestOutputHelper output)
{
    private const int Rounds = 200_000;
    private const int Places = 4096;
    private const int Stride = 256;

    /// <param name="Name">What the pattern checks.</param>
    /// <param name="First">Thread 1. r8 and r9 point at the variables, and eax and ebx are what it saw.</param>
    /// <param name="Second">Thread 2, likewise.</param>
    /// <param name="Forbidden">Whether (eax, ebx) of both threads cannot happen on x86.</param>
    private sealed record Pattern(string Name, Action<Assembler> First, Action<Assembler> Second,
        Func<(uint A, uint B), (uint A, uint B), bool> Forbidden);

    private static Pattern MessagePassing(string name, Action<Assembler> write, Action<Assembler> read) =>
        new(name, write, read, (_, seen) => seen is (1, 0));

    private static Pattern StoreBuffering(string name, Action<Assembler, AssemblerRegister64, AssemblerRegister64> body) =>
        new(name, a => body(a, r8, r9), a => body(a, r9, r8), (one, two) => one.A == 0 && two.A == 0);

    /// <summary>Both the data and the flag are 8 bytes that begin <paramref name="before"/> bytes in front of a 16-byte boundary.</summary>
    private static Pattern AcrossABoundary(string name, int before) => MessagePassing($"message passing across 16 bytes at {name}", a =>
    {
        a.mov(rdx, 1ul << (before * 8));
        a.mov(__qword_ptr[r8 + 16 - before], rdx);
        a.mov(__qword_ptr[r9 - before], rdx);
    }, a =>
    {
        a.mov(rax, __qword_ptr[r9 - before]);
        a.mov(rbx, __qword_ptr[r8 + 16 - before]);
        a.shr(rax, (byte)(before * 8));
        a.shr(rbx, (byte)(before * 8));
    });

    /// <summary>xmm0 = four times 1.</summary>
    private static void Ones(Assembler a)
    {
        a.pcmpeqd(xmm0, xmm0);
        a.psrld(xmm0, 31);
    }

    private static readonly Pattern[] Patterns =
    [
        MessagePassing("message passing", a =>
        {
            a.mov(__dword_ptr[r8], 1);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.mov(ebx, __dword_ptr[r8]);
        }),
        MessagePassing("message passing with vectors", a =>
        {
            a.pcmpeqd(xmm0, xmm0);
            a.psrld(xmm0, 31);
            a.movaps(__xmmword_ptr[r8], xmm0);
            a.movaps(__xmmword_ptr[r9], xmm0);
        }, a =>
        {
            a.movaps(xmm1, __xmmword_ptr[r9]);
            a.movaps(xmm2, __xmmword_ptr[r8]);
            a.movd(eax, xmm1);
            a.movd(ebx, xmm2);
        }),
        MessagePassing("message passing with push, pop and string moves", a =>
        {
            a.mov(rsi, rsp);
            a.mov(eax, 1);
            a.lea(rdi, __[r8]);
            a.stosd();
            a.lea(rsp, __[r9 + 8]);
            a.push(1);
            a.mov(rsp, rsi);
            a.xor(eax, eax);
        }, a =>
        {
            a.mov(rdi, rsp);
            a.mov(rsp, r9);
            a.pop(rax);
            a.mov(rsp, rdi);
            a.mov(rdx, rax);
            a.mov(rsi, r8);
            a.lodsd();
            a.mov(ebx, eax);
            a.mov(eax, edx);
        }),
        MessagePassing("message passing from a vector to a general register", a =>
        {
            a.pcmpeqd(xmm0, xmm0);
            a.psrld(xmm0, 31);
            a.movaps(__xmmword_ptr[r8], xmm0);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.movaps(xmm2, __xmmword_ptr[r8]);
            a.movd(ebx, xmm2);
        }),
        MessagePassing("message passing from a general register to a vector", a =>
        {
            a.pcmpeqd(xmm0, xmm0);
            a.psrld(xmm0, 31);
            a.mov(__dword_ptr[r8], 1);
            a.movaps(__xmmword_ptr[r9], xmm0);
        }, a =>
        {
            a.movaps(xmm1, __xmmword_ptr[r9]);
            a.mov(ebx, __dword_ptr[r8]);
            a.movd(eax, xmm1);
        }),
        MessagePassing("message passing with scalars in vector registers", a =>
        {
            a.mov(edx, 1);
            a.movd(xmm0, edx);
            a.movss(__dword_ptr[r8], xmm0);
            a.movss(__dword_ptr[r9], xmm0);
        }, a =>
        {
            a.movss(xmm1, __dword_ptr[r9]);
            a.movss(xmm2, __dword_ptr[r8]);
            a.movd(eax, xmm1);
            a.movd(ebx, xmm2);
        }),
        MessagePassing("message passing of data across 16 bytes", a =>
        {
            a.mov(edx, 1);
            a.mov(__dword_ptr[r8 + 14], edx);
            a.mov(__dword_ptr[r9], edx);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.mov(ebx, __dword_ptr[r8 + 14]);
        }),
        AcrossABoundary("a multiple of 4", 4),
        AcrossABoundary("an odd address", 5),
        MessagePassing("message passing of data by a string move", a =>
        {
            a.mov(eax, 1);
            a.mov(rdi, r8);
            a.mov(ecx, 5);
            a.rep.stosd();
            a.mov(__dword_ptr[r9], eax);
            a.xor(eax, eax);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.mov(ebx, __dword_ptr[r8 + 16]);
        }),
        MessagePassing("message passing with vectors at any address", a =>
        {
            Ones(a);
            a.movups(__xmmword_ptr[r8], xmm0);
            a.movdqu(__xmmword_ptr[r9], xmm0);
        }, a =>
        {
            a.movups(xmm1, __xmmword_ptr[r9]);
            a.vpaddd(xmm2, xmm3, __xmmword_ptr[r8]);
            a.movd(eax, xmm1);
            a.movd(ebx, xmm2);
        }),
        MessagePassing("message passing with vectors of 32 bytes", a =>
        {
            Ones(a);
            a.vinsertf128(ymm0, ymm0, xmm0, 1);
            a.vmovups(__ymmword_ptr[r8], ymm0);
            a.vmovaps(__ymmword_ptr[r9], ymm0);
        }, a =>
        {
            a.vmovups(ymm1, __ymmword_ptr[r9]);
            a.vmovups(ymm2, __ymmword_ptr[r8]);
            a.vmovd(eax, xmm1);
            a.vextracti128(xmm2, ymm2, 1);
            a.vmovd(ebx, xmm2);
        }),
        MessagePassing("message passing from the upper half of a vector to a general register", a =>
        {
            Ones(a);
            a.movups(__xmmword_ptr[r8], xmm0);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.mov(ebx, __dword_ptr[r8 + 12]);
        }),
        MessagePassing("message passing of a vector across 16 bytes", a =>
        {
            Ones(a);
            a.movups(__xmmword_ptr[r8 + 4], xmm0);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.movups(xmm2, __xmmword_ptr[r8 + 4]);
            a.pextrd(ebx, xmm2, 3);
        }),
        MessagePassing("message passing of a vector at an odd address", a =>
        {
            Ones(a);
            a.movups(__xmmword_ptr[r8 + 3], xmm0);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.movups(xmm2, __xmmword_ptr[r8 + 3]);
            a.pextrd(ebx, xmm2, 3);
        }),
        MessagePassing("message passing by a vector across 16 bytes", a =>
        {
            Ones(a);
            a.mov(__dword_ptr[r8], 1);
            a.movups(__xmmword_ptr[r9 - 12], xmm0);
        }, a =>
        {
            a.movups(xmm1, __xmmword_ptr[r9 - 12]);
            a.mov(ebx, __dword_ptr[r8]);
            a.pextrd(eax, xmm1, 3);
        }),
        MessagePassing("message passing with non-temporal stores and sfence", a =>
        {
            Ones(a);
            a.movntps(__xmmword_ptr[r8], xmm0);
            a.sfence();
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.mov(ebx, __dword_ptr[r8 + 8]);
        }),
        new("load buffering with vectors", a =>
        {
            Ones(a);
            a.movups(xmm1, __xmmword_ptr[r8]);
            a.movups(__xmmword_ptr[r9], xmm0);
            a.movd(eax, xmm1);
        }, a =>
        {
            Ones(a);
            a.movups(xmm1, __xmmword_ptr[r9]);
            a.movaps(__xmmword_ptr[r8], xmm0);
            a.movd(eax, xmm1);
        }, (one, two) => one.A == 1 && two.A == 1),
        new("load buffering", a =>
        {
            a.mov(eax, __dword_ptr[r8]);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            a.mov(eax, __dword_ptr[r9]);
            a.mov(__dword_ptr[r8], 1);
        }, (one, two) => one.A == 1 && two.A == 1),
        StoreBuffering("store buffering with mfence", (a, mine, other) =>
        {
            a.mov(__dword_ptr[mine], 1);
            a.mfence();
            a.mov(eax, __dword_ptr[other]);
        }),
        StoreBuffering("store buffering with xchg", (a, mine, other) =>
        {
            a.mov(edx, 1);
            a.xchg(__dword_ptr[mine], edx);
            a.mov(eax, __dword_ptr[other]);
        }),
        StoreBuffering("store buffering with a locked add elsewhere", (a, mine, other) =>
        {
            a.mov(__dword_ptr[mine], 1);
            a.@lock.add(__dword_ptr[rsp - 64], 0);
            a.mov(eax, __dword_ptr[other]);
        }),
        StoreBuffering("store buffering with a failing cmpxchg elsewhere", (a, mine, other) =>
        {
            a.mov(__dword_ptr[mine], 1);
            a.mov(eax, 5);
            a.@lock.cmpxchg(__dword_ptr[rsp - 64], edx);
            a.mov(eax, __dword_ptr[other]);
        }),

        // The cmpxchg itself is the read here. It stores nothing, and x86 still orders it after all earlier stores.
        StoreBuffering("store buffering with a cmpxchg that fails", (a, mine, other) =>
        {
            a.mov(__dword_ptr[mine], 1);
            FailToExchange(a, other);
        }),
        StoreBuffering("store buffering with a string move and a cmpxchg that fails", (a, mine, other) =>
        {
            a.mov(eax, 1);
            a.mov(rdi, mine);
            a.mov(ecx, 1);
            a.rep.stosd();
            FailToExchange(a, other);
        }),
        StoreBuffering("store buffering with a store at an odd address and a cmpxchg that fails", (a, mine, other) =>
        {
            a.mov(rdx, 1ul << 40);
            a.mov(__qword_ptr[mine - 5], rdx);
            FailToExchange(a, other);
        }),
        StoreBuffering("store buffering with a non-temporal store and a cmpxchg16b that fails", (a, mine, other) =>
        {
            Ones(a);
            a.movntps(__xmmword_ptr[mine], xmm0);
            a.mov(eax, 5);
            a.mov(edx, 5);
            a.@lock.cmpxchg16b(__xmmword_ptr[other]);
        }),
    ];

    /// <summary>eax = [address], by a comparison with a value that is never there.</summary>
    private static void FailToExchange(Assembler a, AssemblerRegister64 address)
    {
        a.mov(eax, 5);
        a.@lock.cmpxchg(__dword_ptr[address], edx);
    }

    [NativeFact]
    public void BarriersKeepTheX86Order()
    {
        foreach (var pattern in Patterns)
        {
            var (forbidden, started) = Race(pattern, MemoryOrdering.Barriers, false);
            Assert.True(started);
            output.WriteLine($"{pattern.Name}: {forbidden} of {Rounds}");
            Assert.True(forbidden == 0, $"{pattern.Name}: {forbidden} forbidden outcomes.");
        }
    }

    /// <summary>
    /// One repeated scasd reads the flag and then the data in front of it. The data is on a cache line of its own, while
    /// others keep the flag's line busy, so that a CPU that may read ahead has every reason to.
    /// </summary>
    [NativeFact]
    public void AScanReadsItsElementsInOrder()
    {
        var pattern = MessagePassing("repe scasd", a =>
        {
            a.mov(__dword_ptr[r8], 1);
            a.mov(__dword_ptr[r9], 1);
        }, a =>
        {
            const int count = 2;
            a.mov(rdi, r9);
            a.mov(rsi, rcx);
            a.mov(ecx, count);
            a.mov(eax, 1);
            a.std();
            a.repe.scasd();
            a.cld();

            // ZF: both were 1. A first difference at the flag leaves count - 1.
            a.sete(bl);
            a.movzx(ebx, bl);
            a.xor(eax, eax);
            a.cmp(ecx, count - 1);
            a.setne(al);
            a.mov(rcx, rsi);
        });
        for (var n = 0; n < 4; n++)
        {
            var (forbidden, started) = Race(pattern, MemoryOrdering.Barriers, false, isContended: true);
            Assert.True(started);
            output.WriteLine($"{forbidden} of {Rounds}");
            Assert.Equal(0, forbidden);
        }
    }

    /// <summary>
    /// The same with plain accesses on threads that macOS switched to x86 ordering. Without the entitlement it only
    /// reports how often this Mac reorders, which shows that the patterns can tell the difference.
    /// </summary>
    [NativeFact]
    public void HardwareOrderingKeepsTheX86Order()
    {
        var allowed = false;
        var probe = new Thread(() => allowed = HardwareOrdering.TryEnable());
        probe.Start();
        probe.Join();
        output.WriteLine(allowed ? "Hardware ordering is on." : "No entitlement: plain accesses without x86 ordering.");
        foreach (var pattern in Patterns)
        {
            var (forbidden, started) = Race(pattern, MemoryOrdering.Hardware, allowed);
            Assert.True(started);
            output.WriteLine($"{pattern.Name}: {forbidden} of {Rounds}");
            Assert.True(!allowed || forbidden == 0, $"{pattern.Name}: {forbidden} forbidden outcomes.");
        }
    }

    /// <summary>Counts the rounds that ended in a forbidden outcome.</summary>
    /// <param name="pattern">What the threads do.</param>
    /// <param name="ordering">How the translations keep the order.</param>
    /// <param name="switchThreads">Whether to switch the threads to x86 ordering.</param>
    /// <param name="isContended">
    /// Uses one pair of variables all the time, with the first right in front of the second, and has two more threads write
    /// to the cache line of the second.
    /// </param>
    private static (int Forbidden, bool Started) Race(Pattern pattern, MemoryOrdering ordering, bool switchThreads, bool isContended = false)
    {
        var variables = (byte*)NativeMemory.AlignedAlloc(Places * Stride, 16384);
        var sync = (ulong*)NativeMemory.AlignedAlloc(256, 256);
        var results = (uint*)NativeMemory.AllocZeroed(Rounds * 16);
        try
        {
            *sync = 0;
            var forbidden = 0;
            var started = true;
            lock (GuestMemory.Gate)
            {
                var second = Place(0, pattern.First, results, isContended);
                Place(second, pattern.Second, results + 2, isContended);
                var threads = new[] { GuestMemory.Code, GuestMemory.Code + second }.Select(entry => new Thread(() =>
                {
                    if (switchThreads && !HardwareOrdering.TryEnable())
                    {
                        Volatile.Write(ref started, false);
                    }

                    using var runner = GuestProgram.Runner(ordering);
                    var stack = stackalloc byte[4096];
                    runner.State->Rip = entry;
                    runner.State->Gpr[4] = ((ulong)stack + 2048) & ~15ul;
                    runner.State->Gpr[10] = (ulong)sync;
                    runner.State->Gpr[14] = (ulong)variables;
                    if (runner.Run() != GuestExit.StopAddress)
                    {
                        Volatile.Write(ref started, false);
                    }
                })).ToArray();
                var hasEnded = false;
                var others = Enumerable.Range(0, isContended ? 2 : 0).Select(n => new Thread(() =>
                {
                    while (!Volatile.Read(ref hasEnded))
                    {
                        Interlocked.Increment(ref *(int*)(variables + 192 + (n * 8)));
                    }
                })).ToArray();
                foreach (var thread in others.Concat(threads))
                {
                    thread.Start();
                }

                foreach (var thread in threads)
                {
                    thread.Join();
                }

                Volatile.Write(ref hasEnded, true);
                foreach (var thread in others)
                {
                    thread.Join();
                }
            }

            for (var round = 0; round < Rounds; round++)
            {
                var at = results + (round * 4);
                forbidden += pattern.Forbidden((at[0], at[1]), (at[2], at[3])) ? 1 : 0;
            }

            return (forbidden, started);
        }
        finally
        {
            NativeMemory.AlignedFree(variables);
            NativeMemory.AlignedFree(sync);
            NativeMemory.Free(results);
        }
    }

    /// <summary>
    /// Writes one thread's program and returns where the next one can go. Every round both threads clear their
    /// share of the variables, meet, race, and store what they saw.
    /// </summary>
    private static uint Place(uint at, Action<Assembler> body, uint* results, bool isContended)
    {
        var a = new Assembler(64);
        var round = a.CreateLabel();
        var cleared = a.CreateLabel();
        var met = a.CreateLabel();
        a.mov(r11, (ulong)results);
        a.xor(r12d, r12d);
        a.xor(r13d, r13d);
        a.Label(ref round);

        // The two variables of this round, on different cache lines.
        a.mov(rdx, r13);
        a.imul(rdx, rdx, 1031);
        a.and(edx, isContended ? 0 : Places - 1);
        a.shl(rdx, 8);
        a.lea(r9, __[r14 + rdx + 128]);
        a.lea(r8, __[r9 - (isContended ? 4 : 128)]);
        for (var n = 0; n < 32; n += 8)
        {
            a.mov(__qword_ptr[r8 + n], 0);
        }

        a.mov(__dword_ptr[r9], 0);
        a.xor(ebx, ebx);
        a.add(r12, 2);
        a.@lock.inc(__qword_ptr[r10]);
        a.Label(ref cleared);
        a.cmp(__qword_ptr[r10], r12);
        a.jb(cleared);
        a.add(r12, 2);
        a.@lock.inc(__qword_ptr[r10]);
        a.Label(ref met);
        a.cmp(__qword_ptr[r10], r12);
        a.jb(met);
        a.xor(eax, eax);
        body(a);
        a.mov(__dword_ptr[r11], eax);
        a.mov(__dword_ptr[r11 + 4], ebx);
        a.add(r11, 16);
        if (isContended)
        {
            // The next round uses the same variables.
            var read = a.CreateLabel();
            a.add(r12, 2);
            a.@lock.inc(__qword_ptr[r10]);
            a.Label(ref read);
            a.cmp(__qword_ptr[r10], r12);
            a.jb(read);
        }

        // Meet again before the next round clears the variables of this one.
        a.inc(r13);
        a.cmp(r13, Rounds);
        a.jb(round);
        a.nop();
        var bytes = ControlFlowTests.AssembleAt(a, GuestMemory.Code + at);
        bytes.CopyTo(GuestMemory.CodeBytes[(int)at..]);
        return at + (((uint)bytes.Length + 63) & ~63u);
    }
}
