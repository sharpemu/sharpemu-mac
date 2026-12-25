// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>One set of translations used by several threads, and guest code that changes.</summary>
public sealed unsafe class SharedCodeTests
{
    private const ulong StackTop = GuestMemory.Data + 4096;

    /// <summary>
    /// Guest code at any address. The CPU never reads it, only the translator does, so it needs no memory there.
    /// </summary>
    private sealed class Pieces
    {
        private readonly ConcurrentDictionary<ulong, byte[]> _pieces = new();

        public void Put(ulong address, Action<Assembler> write)
        {
            var assembler = new Assembler(64);
            write(assembler);
            _pieces[address] = ControlFlowTests.AssembleAt(assembler, address);
        }

        public void Remove(ulong address) => _pieces.TryRemove(address, out _);

        public int Read(ulong address, Span<byte> destination)
        {
            foreach (var (start, bytes) in _pieces)
            {
                if (address - start < (ulong)bytes.Length)
                {
                    var rest = bytes.AsSpan((int)(address - start));
                    var length = Math.Min(rest.Length, destination.Length);
                    rest[..length].CopyTo(destination);
                    return length;
                }
            }

            return 0;
        }

        public GuestCode Translations(nuint bytes = 16 << 20) =>
            new(Read, MemoryOrdering.Barriers, GuestProgram.Stops, default, bytes, true);
    }

    private static GuestExit RunAt(GuestRunner runner, ulong address, ulong stack = StackTop)
    {
        *(ulong*)(stack - 8) = GuestProgram.Stop;
        runner.State->Gpr[4] = stack - 8;
        runner.State->Rip = address;
        return runner.Run();
    }

    [NativeFact]
    public void ManyThreadsShareTheTranslations()
    {
        const int threads = 8;
        const ulong functions = 200;
        const ulong main = 0x10_0000;
        var pieces = new Pieces();
        for (ulong n = 0; n < functions; n++)
        {
            // Every function adds its number, half of them after a call to the one before.
            var number = (int)n;
            var previous = Function(n - 1);
            pieces.Put(Function(n), a =>
            {
                if (number % 2 == 1)
                {
                    a.call(previous);
                }

                a.add(rax, number);
                a.ret();
            });
        }

        pieces.Put(main, a =>
        {
            var loop = a.CreateLabel();
            a.push(rbx);
            a.mov(ebx, 50);
            a.Label(ref loop);
            for (ulong n = 0; n < functions; n++)
            {
                if (n % 3 == 0)
                {
                    a.mov(rcx, Function(n));
                    a.call(rcx);
                }
                else
                {
                    a.call(Function(n));
                }
            }

            a.dec(ebx);
            a.jnz(loop);
            a.pop(rbx);
            a.ret();
        });
        ulong expected = 0;
        for (ulong n = 0; n < functions; n++)
        {
            expected += 50 * (n % 2 == 1 ? n + n - 1 : n);
        }

        lock (GuestMemory.Gate)
        {
            using var code = pieces.Translations();
            var results = new ulong[threads];
            var start = new Barrier(threads);
            RunThreads(threads, index =>
            {
                using var runner = new GuestRunner(code);
                start.SignalAndWait();
                for (var run = 0; run < 3; run++)
                {
                    runner.State->Gpr[0] = 0;
                    Assert.Equal(GuestExit.StopAddress, RunAt(runner, main, GuestMemory.Data + (ulong)((index + 1) * 1024)));
                    results[index] = runner.State->Gpr[0];
                }
            });
            Assert.All(results, result => Assert.Equal(expected, result));

            // Two threads may translate the same code, but only one result is kept.
            Assert.Equal((int)functions + 1, code.RegionCount);
        }

        static ulong Function(ulong n) => 0x20_0000 + (n * 64);
    }

    /// <summary>However the old code was reached before, the new code runs afterwards, and callers stay as they are.</summary>
    [NativeFact]
    public void ChangedCodeIsReachedInEveryWay()
    {
        const ulong callee = 0x20_0000;
        const ulong direct = 0x10_0000;
        const ulong indirect = 0x10_1000;
        const ulong jump = 0x1F_0000;
        var pieces = new Pieces();
        Change(1);
        pieces.Put(direct, a =>
        {
            a.call(callee);
            a.ret();
        });
        pieces.Put(indirect, a =>
        {
            a.mov(rcx, callee);
            a.call(rcx);
            a.ret();
        });
        pieces.Put(jump, a => a.jmp(callee));
        lock (GuestMemory.Gate)
        {
            using var code = pieces.Translations();
            using var runner = new GuestRunner(code);
            var regions = 0;
            for (var value = 1; value <= 5; value++)
            {
                Change(value);
                if (value > 1)
                {
                    code.Invalidate(callee + 1, 1);
                }

                for (var repeat = 0; repeat < 2; repeat++)
                {
                    foreach (var caller in new[] { direct, indirect, jump, callee })
                    {
                        Assert.Equal(GuestExit.StopAddress, RunAt(runner, caller));
                        Assert.Equal((ulong)value, runner.State->Gpr[0]);
                    }
                }

                // The jump and what it goes to are one region.
                Assert.Equal(regions == 0 ? 4 : regions + 2, code.RegionCount);
                regions = code.RegionCount;
            }

            // Next to the code is not in it.
            code.Invalidate(callee - 16, 16);
            code.Invalidate(callee + 6, 100);
            Assert.Equal(GuestExit.StopAddress, RunAt(runner, direct));
            Assert.Equal(regions, code.RegionCount);

            pieces.Remove(callee);
            code.Invalidate(callee, 6);
            foreach (var caller in new[] { direct, indirect })
            {
                Assert.Equal(GuestExit.UnmappedCode, RunAt(runner, caller));
                Assert.Equal(callee, runner.State->Rip);
            }
        }

        void Change(int value) => pieces.Put(callee, a =>
        {
            a.mov(eax, value);
            a.ret();
        });
    }

    /// <summary>The host changes the code that its guest is going to return to, then a string of x87 code.</summary>
    [NativeFact]
    public void CodeCanChangeWhileItWaitsForTheHost()
    {
        const ulong main = 0x10_0000;
        const ulong import = GuestProgram.Import;
        var pieces = new Pieces();
        Change(1, true);
        lock (GuestMemory.Gate)
        {
            using var code = new GuestCode(pieces.Read, MemoryOrdering.Barriers, GuestProgram.Stops);
            using var runner = new GuestRunner(code);
            var state = runner.State;
            for (var value = 1; value < 6; value++)
            {
                Assert.Equal(GuestExit.StopAddress, RunAt(runner, main));
                Assert.Equal(import, state->Rip);
                Change(value + 1, value % 2 == 0);
                code.Invalidate(main, 64);
                state->Rip = *(ulong*)state->Gpr[4];
                state->Gpr[4] += 8;
                Assert.Equal(GuestExit.StopAddress, runner.Run());
                Assert.Equal(GuestProgram.Stop, state->Rip);
                Assert.Equal((ulong)value + 1, state->Gpr[0]);
                Assert.Equal(value % 2 == 0 ? 1.0 : 0.0, *(double*)(GuestMemory.Data + 64));
            }
        }

        void Change(int value, bool one) => pieces.Put(main, a =>
        {
            a.mov(rcx, import);
            a.call(rcx);
            a.mov(eax, value);
            if (one)
            {
                a.fld1();
            }
            else
            {
                a.fldz();
            }

            a.mov(rcx, GuestMemory.Data + 64);
            a.fstp(__qword_ptr[rcx]);
            a.ret();
        });
    }

    /// <summary>
    /// Threads call a function whose constant the host keeps increasing. Each thread must see it grow: a smaller
    /// one after a larger one would mean that a dropped translation was reached again.
    /// </summary>
    [NativeFact]
    public void CodeCanChangeWhileOthersRunIt()
    {
        const int threads = 4;
        const int changes = 3000;
        const ulong callee = 0x20_0000;
        const ulong main = 0x10_0000;
        var pieces = new Pieces();
        Change(1);
        pieces.Put(main, a =>
        {
            // rdi counts how often the value fell; rsi is the last one and ebx says how often to call.
            var loop = a.CreateLabel();
            var fine = a.CreateLabel();
            a.Label(ref loop);
            a.call(callee);
            a.cmp(rax, rsi);
            a.jae(fine);
            a.inc(rdi);
            a.Label(ref fine);
            a.mov(rsi, rax);
            a.mov(rcx, callee);
            a.call(rcx);
            a.cmp(rax, rsi);
            a.setb(cl);
            a.movzx(ecx, cl);
            a.add(rdi, rcx);
            a.mov(rsi, rax);
            a.dec(ebx);
            a.jnz(loop);
            a.ret();
        });
        lock (GuestMemory.Gate)
        {
            using var code = pieces.Translations(64 << 20);
            var done = false;
            var seen = new ulong[threads];
            RunThreads(threads + 1, index =>
            {
                if (index == threads)
                {
                    // The caller and the first version of the callee.
                    Assert.True(SpinWait.SpinUntil(() => code.RegionCount == 2, 10_000), "Nobody started.");
                    for (var value = 2; value <= changes; value++)
                    {
                        Change(value);
                        var regions = code.RegionCount;
                        code.Invalidate(callee, 6);

                        // Until a thread has come out of the old code and translated the new.
                        Assert.True(SpinWait.SpinUntil(() => code.RegionCount > regions, 10_000), $"Nobody saw change {value}.");
                    }

                    Volatile.Write(ref done, true);
                    return;
                }

                using var runner = new GuestRunner(code);
                var state = runner.State;
                bool last;
                do
                {
                    last = Volatile.Read(ref done);
                    state->Gpr[3] = 200;
                    Assert.Equal(GuestExit.StopAddress, RunAt(runner, main, GuestMemory.Data + (ulong)((index + 1) * 512)));
                    Assert.Equal(0ul, state->Gpr[7]);
                }
                while (!last);
                seen[index] = state->Gpr[6];
            });
            Assert.All(seen, value => Assert.Equal((ulong)changes, value));
            Assert.Equal(changes + 1, code.RegionCount);
        }

        void Change(int value) => pieces.Put(callee, a =>
        {
            a.mov(eax, value);
            a.ret();
        });
    }

    /// <summary>More indirect targets than one set of the dispatch table holds, and the address that an empty entry has.</summary>
    [NativeFact]
    public void TheDispatchTableTellsCollidingAddressesApart()
    {
        const ulong main = 0x10_0000;
        foreach (var first in new ulong[] { 0, 0x1230 })
        {
            var targets = Enumerable.Range(0, GuestCode.TableWays * 2)
                .Select(n => first + ((ulong)n << 40)).ToArray();
            Assert.Single(targets.Select(GuestCode.SetOf).Distinct());
            var pieces = new Pieces();
            for (var n = 0; n < targets.Length; n++)
            {
                var weight = 1 << (n * 3);
                pieces.Put(targets[n], a =>
                {
                    a.add(rax, weight);
                    a.ret();
                });
            }

            pieces.Put(main, a =>
            {
                for (var round = 0; round < 7; round++)
                {
                    foreach (var target in targets)
                    {
                        a.mov(rcx, target);
                        a.call(rcx);
                    }
                }

                a.ret();
            });
            lock (GuestMemory.Gate)
            {
                using var code = pieces.Translations();
                using var runner = new GuestRunner(code);
                Assert.Equal(GuestExit.StopAddress, RunAt(runner, main));
                Assert.Equal((1ul << (targets.Length * 3)) - 1, runner.State->Gpr[0]);
            }
        }
    }

    /// <summary>A direct branch reaches 128 MiB. Farther ones go through the dispatcher.</summary>
    [NativeFact]
    public void RegionsCanBeTooFarApartForABranch()
    {
        const ulong main = 0x10_0000;
        const ulong callee = 0x20_0000;
        var pieces = new Pieces();
        pieces.Put(main, a =>
        {
            for (var n = 0; n < 10; n++)
            {
                a.call(callee);
            }

            a.ret();
        });
        pieces.Put(callee, a =>
        {
            a.inc(rax);
            a.ret();
        });
        lock (GuestMemory.Gate)
        {
            foreach (var calleeFirst in new[] { false, true })
            {
                using var code = pieces.Translations(200 << 20);
                using var runner = new GuestRunner(code);
                Assert.NotEqual(0, code.Find(calleeFirst ? callee : main, false));
                code.Memory.Skip(130 << 20);
                for (var run = 1; run <= 3; run++)
                {
                    Assert.Equal(GuestExit.StopAddress, RunAt(runner, main));
                    Assert.Equal((ulong)run * 10, runner.State->Gpr[0]);
                }

                Assert.Equal(2, code.RegionCount);
                Assert.True(code.CodeBytes > 130 << 20);
            }
        }
    }

    [NativeFact]
    public void AFullCodeMemoryIsReported()
    {
        var pieces = new Pieces();
        pieces.Put(0x10_0000, a => a.ret());
        lock (GuestMemory.Gate)
        {
            using var code = pieces.Translations(1 << 20);
            using var runner = new GuestRunner(code);
            code.Memory.Skip((1 << 20) - code.CodeBytes);
            var failure = Assert.Throws<InvalidOperationException>(() => RunAt(runner, 0x10_0000));
            Assert.Contains("1 MiB", failure.Message, StringComparison.Ordinal);
        }
    }

    /// <summary>After it, nothing is translated while the guest runs, and functions that jump to another do not copy it.</summary>
    [NativeFact]
    public void PreparedFunctionsAreTranslatedOnce()
    {
        const int count = 300;
        const ulong main = 0x10_0000;
        var pieces = new Pieces();
        var functions = Enumerable.Range(0, count).Select(n => 0x20_0000 + ((ulong)n * 32)).ToArray();
        for (var n = 0; n < count; n++)
        {
            var next = n + 1 < count ? functions[n + 1] : 0;
            pieces.Put(functions[n], a =>
            {
                a.inc(rax);
                if (next != 0)
                {
                    a.jmp(next);
                }
                else
                {
                    a.ret();
                }
            });
        }

        pieces.Put(main, a =>
        {
            a.mov(rcx, functions[0]);
            a.call(rcx);
            a.call(functions[count / 2]);
            a.ret();
        });
        lock (GuestMemory.Gate)
        {
            using var code = pieces.Translations();
            const ulong unreadable = 0x90_0000;
            code.Prepare([main, .. functions, unreadable], 4);
            Assert.Equal(count + 1, code.RegionCount);
            var bytes = code.CodeBytes;
            using var runner = new GuestRunner(code);
            Assert.Equal(GuestExit.StopAddress, RunAt(runner, main));
            Assert.Equal((ulong)(count + (count / 2)), runner.State->Gpr[0]);
            Assert.Equal(bytes, code.CodeBytes);
        }
    }

    [Fact]
    public void SiteMapsKeepEverySite()
    {
        var random = new Random(5);
        var sites = new List<GuestSite>();
        var (word, guest) = (0, 0x9_0000_0000ul);
        for (var n = 0; n < 2000; n++)
        {
            sites.Add(new GuestSite(word, guest));
            word += random.Next(20) == 0 ? random.Next(1, 1000) : random.Next(1, 6);
            guest += random.Next(20) == 0 ? (ulong)random.NextInt64(-1 << 20, 1 << 20) : (ulong)random.Next(1, 16);
        }

        sites.Add(new GuestSite(word, ulong.MaxValue));
        sites.Add(new GuestSite(word + 1, 0));
        var map = SiteMap.Encode(sites);
        Assert.InRange(map.Length, 1, sites.Count * 3);
        for (var n = 0; n < sites.Count; n++)
        {
            Assert.Equal(sites[n].Guest, SiteMap.Find(map, sites[n].Word));
            var behind = n + 1 < sites.Count ? sites[n + 1].Word - 1 : sites[n].Word + 100;
            Assert.Equal(sites[n].Guest, SiteMap.Find(map, behind));
        }
    }

    /// <summary>Runs threads to their end and reports the first failure in any of them.</summary>
    private static void RunThreads(int count, Action<int> body)
    {
        var failures = new ConcurrentQueue<Exception>();
        var threads = Enumerable.Range(0, count).Select(index => new Thread(() =>
        {
            try
            {
                body(index);
            }
            catch (Exception exception)
            {
                failures.Enqueue(exception);
            }
        })).ToList();
        threads.ForEach(thread => thread.Start());
        threads.ForEach(thread => thread.Join());
        if (failures.TryPeek(out var failure))
        {
            throw new InvalidOperationException("A thread failed.", failure);
        }
    }
}
